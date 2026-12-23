"""Create public-test-compatible local fixtures without a dataset or a checkpoint."""

from pathlib import Path

import numpy as np
import torch

from armhar import binary, integer, routing
from armhar.artifacts import atomic_write, digest, write_json
from armhar.data import Windows
from armhar.deploy import assemble, records
from armhar.export import verification_bytes, write_c
from armhar.model import WIDTHS, ActivityNet


def patterns():
    random = np.random.default_rng(117)
    data = [np.full((128, 6), val, np.int8) for val in (0, 127, -127)]
    ramp = np.tile(np.linspace(-127, 127, 128, dtype=np.int8)[:, None], (1, 6))
    data.extend([ramp, np.where(ramp.astype(int) % 2, 127, -127).astype(np.int8)])
    for t in (0, 1, 126, 127):
        x = np.zeros_like(ramp)
        x[t] = [127, -127] * 3
        data.append(x)
    data.extend(random.integers(-127, 128, size=(7, 128, 6), dtype=np.int8))
    return np.stack(data)


def generate(root=Path("build/fixtures")):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    x = patterns()
    for width in WIDTHS:
        net = ActivityNet(width).eval().folded()
        for mask, values in integer.MASKS.items():
            bits = dict(zip(integer.ELIGIBLE, values, strict=True))
            raw, _ = binary.encode(width, integer.quantize(net, bits))
            path = root / f"{width}-{mask}"
            path.mkdir(parents=True, exist_ok=True)
            write_c(path, raw)
            atomic_write(path / "model.bin", raw)
            checks = integer.forward(binary.decode(raw), x)
            atomic_write(path / "vectors.bin", verification_bytes(x, checks))
            write_json(path / "complete.json", {"synthetic": True, "rows": len(x)})
    # A deliberate two-model fixture exercises the entropy router even if a
    # single profile wins every development search.
    dest = root.parent / "test-bank"
    blobs = {i: (root / routing.PROFILES[i] / "model.bin").read_bytes() for i in (0, 7)}
    q = np.zeros((3, 12))
    q[0, 0] = 1
    q[1:, 7] = 1
    policy = routing.table((0, 7), {"local": q, "global": q.mean(0)}, 0, [0] * 12)
    cuts = [256, 2048]
    bank = assemble(policy, blobs, cuts, [0] * 6, [1] * 6)
    atomic_write(dest / "bank.bin", bank)
    logits = np.zeros((12, len(x), 6), np.int16)
    for i, raw in blobs.items():
        logits[i] = integer.forward(binary.decode(raw), x)["out"]
    h = routing.entropy(x)
    arrays = {
        "entropy": h,
        "bin": np.searchsorted(cuts, h),
        "logits": logits,
        "grants": np.full((1, len(x)), 512),
    }
    ids = np.arange(len(x))
    cases = records(policy, arrays, Windows(x, ids, ids, ids))
    atomic_write(dest / "cases.bin", cases)
    write_json(
        dest / "bank.json",
        {
            "profiles": ["XS-I8", "M-MIX"],
            "sha256": digest(dest / "bank.bin"),
            "cases_sha256": digest(dest / "cases.bin"),
            "synthetic": True,
        },
    )
    print(f"Wrote 12 fixtures under {root} and one diagnostic bank under {dest}")


if __name__ == "__main__":
    generate()
