"""Fine-tune folded models while simulating the fixed-point operators."""

from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import data, integer
from .artifacts import digest, read_json, write_json
from .export import export_model, restore
from .metrics import scores
from .model import inputs
from .training import latest, new_attempt, optimizer, run_folder, save_checkpoint, step, subset


def quantized(x, low, high):
    """Forward rounds half away from zero. Backward differentiates through the clip."""
    bounded = x.clamp(low, high)
    with torch.no_grad():
        exact = bounded.sign() * (bounded.abs() + 0.5).floor()
    return bounded + (exact - bounded).detach()


class Simulated(nn.Module):
    """Integer units in FP32 tensors for gradients. Selection always uses the integer engine."""

    def __init__(self, model, bits, sw):
        super().__init__()
        # Folding creates new bias tensors on bias-free convolutions. Explicitly
        # include those offsets when adapting the floating-point master weights.
        self.net = model.requires_grad_(True)
        self.bits = bits
        self.sw = {k: torch.tensor(v, dtype=torch.float32) for k, v in sw.items()}
        layers = integer.quantize(model, bits, sw)
        self.mul = {k: torch.from_numpy(v.mult).float() / integer.UNIT for k, v in layers.items()}

    def op(self, name, x, skip=0):
        module = getattr(self.net, name)
        kernel = module.weight
        sw = self.sw[name]
        peak = 2 ** (self.bits.get(name, 8) - 1) - 1
        w = quantized(kernel / sw.view(-1, *([1] * (kernel.ndim - 1))), -peak, peak)
        bias = quantized(module.bias / (sw * integer.SCALE), -(2**31), 2**31 - 1)
        if kernel.ndim == 3:
            acc = F.conv1d(
                x, w, bias, module.stride, module.padding, module.dilation, module.groups
            )
            out = acc * self.mul[name].view(1, -1, 1)
        else:
            out = F.linear(x, w, bias) * self.mul[name]
        if name == "out":
            return quantized(out, -32768, 32767) / 256
        return quantized(out + skip, 0, 127)

    def forward(self, x):
        x = quantized(x / integer.SCALE, -127, 127)
        x = self.op("pw1", self.op("dw1", x))
        skip = self.op("pw2", self.op("dw2", F.pad(x, (1, 2))))
        y = self.op("rpw", self.op("rdw", skip), skip)
        pooled = quantized(y.mean(-1), 0, 127)
        return self.op("out", self.net.drop(self.op("fc1", pooled)))


def fine_tune(width, seed, mask, smoke=False, *, folder=data.DATA, root=Path("runs")):
    net, info = restore(width, seed, smoke, folder, root)
    ptq = latest(run_folder(width, seed, smoke, "ptq-" + mask, root))
    profile = read_json(ptq / "profile.json")
    if (
        profile["checkpoint"] != info["best_sha256"]
        or digest(ptq / "model.bin") != profile["sha256"]
    ):
        raise ValueError("Re-export the current checkpoint before fine-tuning")
    cal = read_json(ptq / "calibration.json")
    bits = dict(zip(cal["order"], integer.MASKS[mask], strict=True))
    sw = integer.scales(net, bits)
    sim = Simulated(net, bits, sw)
    path = new_attempt(run_folder(width, seed, smoke, "qat-" + mask, root))
    meta = {
        "mask": mask,
        "seed": seed,
        "smoke": smoke,
        "normalization": info["data"],
        "stage": "qat",
        "qat_revision": 2,
        "checkpoint": info["best_sha256"],
        "ptq": profile["sha256"],
    }
    write_json(path / "started.json", meta)
    write_json(path / "frozen_scales.json", {k: v.tolist() for k, v in sw.items()})
    fit = data.load("fit", folder)
    if smoke:
        fit = subset(fit, seed)
    stop = data.load("stop", folder, integer=True)
    x, y = inputs(fit.x), torch.from_numpy(fit.y)
    weights = len(y) / (6 * torch.bincount(y, minlength=6).float())
    opt = optimizer(sim, 1e-4)
    best = (-1.0, float("-inf"))
    best_epoch = 0
    history = []
    for epoch in range(1, 2 if smoke else 21):
        start = monotonic()
        sim.train()
        loss = 0.0
        norms = []
        for idx in torch.randperm(len(y)).split(128):
            value, norm = step(sim, opt, x[idx], y[idx], weights)
            loss += value * len(idx)
            norms.append(norm)
        sim.eval()
        logits, saturated = integer.predict(integer.quantize(net, bits, sw), stop.x)
        report = scores(stop.y, logits.argmax(1), stop.subject)
        ce = F.cross_entropy(
            torch.from_numpy(logits).float() / 256, torch.from_numpy(stop.y)
        ).item()
        key = (report["macro_f1"], -ce)
        history.append(
            {
                "epoch": epoch,
                "seconds": monotonic() - start,
                "train_loss": loss / len(y),
                "stop": report,
                "loss": ce,
                "saturations": saturated,
                "max_grad": max(norms),
            }
        )
        if key > best:
            best_epoch = epoch
            best = key
            save_checkpoint(
                path / "best.pt", {"model": net.state_dict(), "epoch": epoch, "meta": meta}
            )
        save_checkpoint(
            path / "last.pt",
            {
                "model": net.state_dict(),
                "epoch": epoch,
                "meta": meta,
                "optimizer": opt.state_dict(),
                "rng": torch.get_rng_state(),
            },
        )
        write_json(path / "history.json", history)
        if epoch - best_epoch >= 6:
            break
    state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(state["model"])
    meta.update(best_epoch=best_epoch, epochs=epoch, best_sha256=digest(path / "best.pt"))
    return export_model(path, net.eval(), bits, meta, cal, folder, sw)


def sanity(folder=data.DATA):
    """Simple reference scores on stop people. Standardization is fit on fit people only."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def summarize(x):
        return np.concatenate([f(x, axis=1) for f in (np.mean, np.std, np.min, np.max)], axis=1)

    fit, stop = data.load("fit", folder), data.load("stop", folder)
    majority = int(np.bincount(fit.y).argmax())
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=17))
    classifier.fit(summarize(fit.x), fit.y)
    baseline = classifier.predict(summarize(stop.x))
    return {
        "majority": scores(stop.y, np.full_like(stop.y, majority), stop.subject),
        "logistic": scores(stop.y, baseline, stop.subject),
    }
