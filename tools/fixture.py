"""Create public-test-compatible local fixtures without a dataset or a checkpoint."""

from pathlib import Path

import numpy as np
import torch

from armhar import binary, integer
from armhar.artifacts import atomic_write, write_json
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
    print(f"Wrote 12 fixtures under {root}")


if __name__ == "__main__":
    generate()
