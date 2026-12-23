"""Convert folded weights into a portable binary, C array and verification vectors."""

from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from . import data, integer
from .artifacts import atomic_write, digest, read_json, write_json
from .binary import decode, encode
from .layout import SCHEDULES, layout
from .metrics import scores
from .model import ActivityNet, inputs
from .training import check_fold, latest, new_attempt, revision, run_folder, setup


def restore(width, seed, smoke, folder=data.DATA, root=Path("runs")):
    setup(seed)
    path = latest(run_folder(width, seed, smoke, root=root))
    meta = read_json(path / "complete.json")
    if (
        digest(path / "best.pt") != meta["best_sha256"]
        or digest(folder / "manifest.json") != meta["data"]
    ):
        raise ValueError("Training inputs or weights changed")
    state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    if any(state["meta"][k] != v for k, v in [("width", width), ("seed", seed), ("smoke", smoke)]):
        raise ValueError("Checkpoint mismatch")
    model = ActivityNet(width)
    model.load_state_dict(state["model"])
    model.eval()
    check_fold(model, data.load("fit", folder))
    return model.folded(), meta


@torch.no_grad()
def calibrate(model, fit):
    from sklearn.model_selection import StratifiedShuffleSplit

    if len(fit.y) > 2048:
        split = StratifiedShuffleSplit(n_splits=1, train_size=2048, random_state=240)
        idx, _ = next(split.split(fit.x, fit.y))
        fit = fit.take(idx)
    hist = {k: np.zeros(16, dtype=np.int64) for k in integer.ELIGIBLE}
    for batch in inputs(fit.x).split(128):
        for name, x in model(batch, features=True).items():
            hist[name] += np.histogram(x.numpy(), 16, range=(0, 6))[0]
    entropy = {}
    for k, v in hist.items():
        p = v[v > 0] / v.sum()
        entropy[k] = float(-p @ np.log2(p) / 4)
    return {
        "entropy": entropy,
        "order": sorted(integer.ELIGIBLE, key=entropy.get),
        "calibration_rows": fit.row.tolist(),
    }


def write_c(path, raw):
    lines = [", ".join(map(str, raw[i : i + 16])) + "," for i in range(0, len(raw), 16)]
    header = f"#pragma once\n#include <stdint.h>\nextern const uint8_t har_model[{len(raw)}];\n"
    source = '#include "model_data.h"\n_Alignas(16) const uint8_t har_model[] = {\n'
    atomic_write(path / "model_data.h", header.encode())
    atomic_write(path / "model_data.c", (source + "\n".join(lines) + "\n};\n").encode())


TRACE = ("dw1", "pw1", "dw2", "pw2", "rdw", "rpw", "pool", "fc1", "out")


def verification_bytes(x, checks):
    """Raw records for native testing, with logits first for the ARM smoke test."""
    order = ("out", *TRACE[:-1])
    return b"".join(
        row.tobytes()
        + b"".join(
            checks[name][i].astype("<i2" if name == "out" else "i1").tobytes() for name in order
        )
        for i, row in enumerate(x)
    )


@torch.no_grad()
def export_model(path, net, bits, meta, cal, folder=data.DATA, frozen_scales=None):
    width = net.width
    layers = integer.quantize(net, bits, frozen_scales)
    raw, offsets = encode(width, layers)
    decoded = decode(raw)
    for name, l in layers.items():
        for attr in ("weight", "bias", "mult"):
            np.testing.assert_array_equal(getattr(l, attr), getattr(decoded[name], attr))
    q = data.load("stop", folder, integer=True)
    logits, saturated = integer.predict(decoded, q.x)
    predicted = logits.argmax(1)
    stop = scores(q.y, predicted, q.subject)
    reference = torch.cat([net(t) for t in inputs(data.load("stop", folder).x).split(256)]).numpy()
    fit = data.load("fit", folder)
    samples = np.arange(128)
    x = data.quantize_input(fit.x[samples])
    checks = integer.forward(decoded, x)
    buf = BytesIO()
    np.savez(buf, x=x, row=fit.row[samples], floating=net(inputs(fit.x[samples])).numpy(), **checks)
    atomic_write(path / "vectors.npz", buf.getvalue())
    atomic_write(path / "vectors.bin", verification_bytes(x, checks))
    atomic_write(path / "model.bin", raw)
    write_c(path, raw)
    write_json(path / "calibration.json", cal)
    profile = {
        **meta,
        "schema": 1,
        "width": width,
        "axes": data.AXES,
        "source": revision(),
        "length": len(raw),
        "sha256": digest(path / "model.bin"),
        "layers": offsets,
        "workspace": {k: layout(width, k) for k in SCHEDULES},
        "saturations": saturated,
        "stop": stop,
        "float_disagreements": int((predicted != reference.argmax(1)).sum()),
    }
    write_json(path / "profile.json", profile)
    summary = {
        "path": str(path),
        "bytes": len(raw),
        "sha256": profile["sha256"],
        "stop_macro_f1": stop["macro_f1"],
        "saturations": saturated,
        "smoke": meta["smoke"],
    }
    write_json(path / "complete.json", summary)
    return summary


def convert(width, seed, mask, smoke=False, *, folder=data.DATA, root=Path("runs")):
    net, info = restore(width, seed, smoke, folder, root)
    cal = calibrate(net, data.load("fit", folder))
    bits = dict(zip(cal["order"], integer.MASKS[mask], strict=True))
    path = new_attempt(run_folder(width, seed, smoke, "ptq-" + mask, root))
    meta = {
        "mask": mask,
        "seed": seed,
        "smoke": smoke,
        "normalization": info["data"],
        "stage": "ptq",
        "checkpoint": info["best_sha256"],
    }
    return export_model(path, net, bits, meta, cal, folder)
