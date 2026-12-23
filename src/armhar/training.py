"""Deterministic CPU training with explicit development roles."""

import math
import random
import subprocess
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import data
from .artifacts import atomic_write, digest, write_json
from .metrics import scores
from .model import ActivityNet, inputs


def setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unversioned"


def run_folder(width, seed, smoke, stage="fp32", root=Path("runs")):
    group = "smoke" if smoke else "development"
    return root / group / f"{width}-{seed}" / stage


def new_attempt(group):
    group.mkdir(exist_ok=True, parents=True)
    for i in range(1, 10000):
        path = group / f"attempt-{i:04}"
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path
    raise RuntimeError("Attempt limit reached")


def latest(group):
    complete = sorted(group.glob("attempt-*/complete.json"))
    if not complete:
        raise FileNotFoundError(f"Missing successful run in {group}")
    return complete[-1].parent


def save_checkpoint(path, state):
    buf = BytesIO()
    torch.save(state, buf)
    atomic_write(path, buf.getvalue())


def subset(w, seed):
    """Choose a reproducible 32-window batch with every class represented."""
    rng = np.random.default_rng(seed)
    return w.take(
        np.concatenate(
            [rng.choice(np.flatnonzero(w.y == k), 5 + (k < 2), replace=False) for k in range(6)]
        )
    )


def optimizer(model, lr):
    decay = [p for p in model.parameters() if p.ndim > 1]
    other = [p for p in model.parameters() if p.ndim <= 1]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 1e-4}, {"params": other, "weight_decay": 0}], lr=lr
    )


def step(model, opt, x, y, weights=None):
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y, weight=weights)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    opt.step()
    return loss.item(), float(norm)


def overfit(seed=17):
    setup(seed)
    w = subset(data.load("fit"), seed)
    x, y = inputs(w.x), torch.from_numpy(w.y)
    net = ActivityNet("XS", dropout=0)
    opt = optimizer(net, 0.003)
    for update in range(1, 501):
        loss, _ = step(net, opt, x, y)
        with torch.no_grad():
            accuracy = float((net.eval()(x).argmax(1) == y).float().mean())
            net.train()
        if accuracy >= 0.95:
            return {
                "updates": update,
                "examples": 32,
                "training_accuracy": accuracy,
                "loss": loss,
                "checkpoint": "discarded",
            }
    raise RuntimeError(f"32-window diagnostic failed after 500 updates: {accuracy}")


@torch.no_grad()
def validate(model, w):
    model.eval()
    logits = torch.cat([model(t) for t in inputs(w.x).split(256)])
    loss = F.cross_entropy(logits, torch.from_numpy(w.y)).item()
    if not math.isfinite(loss):
        raise ValueError("Nonfinite validation loss")
    return {"loss": loss, **scores(w.y, logits.argmax(1).numpy(), w.subject)}


@torch.no_grad()
def check_fold(net, fit):
    x = inputs(fit.x[:128])
    raw = net.eval()(x)
    fused = net.folded()(x)
    torch.testing.assert_close(raw, fused, atol=1e-5, rtol=1e-4)
    return (raw - fused).abs().max().item()


def train(width, seed, smoke=False, *, folder=data.DATA, root=Path("runs")):
    setup(seed)
    fit, stop = data.load("fit", folder), data.load("stop", folder)
    chosen = subset(fit, seed) if smoke else fit
    path = new_attempt(run_folder(width, seed, smoke, root=root))
    meta = {
        "seed": seed,
        "width": width,
        "smoke": smoke,
        "revision": revision(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "threads": torch.get_num_threads(),
        "data": digest(folder / "manifest.json"),
        "training_rows": len(chosen.y),
    }
    write_json(path / "started.json", meta)
    started = time.monotonic()
    x, y = inputs(chosen.x), torch.from_numpy(chosen.y)
    weights = len(y) / (6 * torch.bincount(y, minlength=6).float())
    model = ActivityNet(width)
    opt = optimizer(model, 1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", patience=5, factor=0.5, min_lr=1e-5
    )
    best = (-1.0, -math.inf)
    best_epoch = 0
    history = []
    for epoch in range(1, 2 if smoke else 101):
        start = time.monotonic()
        model.train()
        losses = []
        norms = []
        for idx in torch.randperm(len(y)).split(128):
            value, norm = step(model, opt, x[idx], y[idx], weights)
            losses.append(value * len(idx))
            norms.append(norm)
        report = validate(model, stop)
        key = (report["macro_f1"], -report["loss"])
        entry = {
            "epoch": epoch,
            "train_loss": sum(losses) / len(y),
            "stop": report,
            "lr": opt.param_groups[0]["lr"],
            "max_grad": max(norms),
            "seconds": time.monotonic() - start,
        }
        history.append(entry)
        scheduler.step(key[0])
        snapshot = {"model": model.state_dict(), "meta": meta, "epoch": epoch}
        if key > best:
            best = key
            best_epoch = epoch
            save_checkpoint(path / "best.pt", snapshot)
        save_checkpoint(
            path / "last.pt",
            {
                **snapshot,
                "optimizer": opt.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(legacy=False)["state"]["key"].tolist(),
            },
        )
        write_json(path / "history.json", history)
        if epoch - best_epoch >= 15:
            break
    checkpoint = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    error = check_fold(model, fit)
    result = {
        **meta,
        "epochs": epoch,
        "best_epoch": best_epoch,
        "stop_macro_f1": best[0],
        "fold_error": error,
        "seconds": time.monotonic() - started,
        "best_sha256": digest(path / "best.pt"),
    }
    write_json(path / "complete.json", result)
    return {**result, "run": str(path)}
