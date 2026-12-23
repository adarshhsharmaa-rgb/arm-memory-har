"""Build one immutable bank plus independent replay records for the C dispatcher."""

import struct
from pathlib import Path

import numpy as np

from . import data
from . import routing as rt
from .artifacts import atomic_write, digest, read_json, write_json
from .binary import checksum, decode
from .experiment import ROOT, load_cache
from .layout import align

HEADER = struct.Struct("<4sBBBBII")
ENTRY = struct.Struct("<IIHHHH")
RECORD = struct.Struct("<768sHHB6h")


def assemble(policy, blobs, cuts, mean, scale):
    indices = policy["bank"]
    n = len(indices)
    bins = len(policy["cells"][0])
    if not 1 <= n <= 3 or policy["family"] != "adaptive":
        raise ValueError("Deploy one to three adaptive profiles")
    levels = policy["levels"] if n > 1 else []
    base = 64 + n * 16
    blob = bytearray(base)
    struct.pack_into("<12f", blob, 16, *mean, *scale)
    if bins > 1:
        if len(cuts) + 1 != bins:
            raise ValueError("Entropy breakpoints changed")
        blob.extend(struct.pack("<131H", *rt.HIST, cuts[0], cuts[-1]))
    if n > 1:
        blob.extend(struct.pack(f"<{len(levels)}H", *levels))
        for row in policy["cells"]:
            blob.extend(255 if c < 0 else 4 * indices.index(c // 4) + c % 4 for c in row)
    blob.extend(bytes(align(len(blob)) - len(blob)))
    for k, i in enumerate(indices):
        raw = blobs[i]
        decode(raw)
        ENTRY.pack_into(
            blob,
            64 + k * 16,
            len(blob),
            len(raw),
            i,
            int(rt.NEED[4 * i + 2]),
            int(rt.NEED[4 * i + 3]),
            0,
        )
        blob.extend(raw)
    sizes = [len(blobs.get(i, b"")) for i in range(12)]
    if len(blob) != rt.bank_size(policy, sizes) or len(blob) > rt.BANK:
        raise ValueError("Inconsistent bank length or flash exceeded")
    HEADER.pack_into(blob, 0, b"BNK1", n, bins, len(levels), 0, len(blob), checksum(blob[16:]))
    return bytes(blob)


def records(policy, arrays, windows):
    limits = policy["levels"]
    boundaries = np.array(sorted({0, 16384, *[g + d for g in limits for d in (-1, 0, 1)]}))
    # Start with boundary cases so even short ARM replays include rejected requests.
    first = np.resize(boundaries, 128)
    grants = np.concatenate([first, arrays["grants"].ravel()])
    ids = np.concatenate(
        [
            np.arange(len(first)) % len(windows.x),
            np.tile(np.arange(len(windows.x)), len(arrays["grants"])),
        ]
    )
    action = rt.lookup(policy, grants, arrays["bin"][ids])
    buf = bytearray()
    for g, i, c in zip(grants, ids, action, strict=True):
        logits = arrays["logits"][c // 4, i] if c >= 0 else [0] * 6
        buf.extend(
            RECORD.pack(
                windows.x[i].tobytes(), g, arrays["entropy"][i], c if c >= 0 else 255, *logits
            )
        )
    return bytes(buf)


def package(seed, method, root=ROOT):
    folder = root / str(seed)
    meta, arrays = load_cache(folder)
    results = read_json(folder / "results.json")
    if results["inputs"] != digest(folder / "inputs.json"):
        raise ValueError("Stale comparison results")
    selected = results["methods"][method]
    if not selected["eligible"]:
        raise ValueError("No eligible policy")
    policy = selected["policy"]
    blobs = {}
    for i in policy["bank"]:
        info = meta["profiles"][i]
        path = Path(info["path"]) / "model.bin"
        if digest(path) != info["sha256"]:
            raise ValueError("Changed model")
        blobs[i] = path.read_bytes()
    card = read_json(data.DATA / "manifest.json")
    raw = assemble(policy, blobs, meta["cuts"], card["mean"], card["scale"])
    target = folder / method
    atomic_write(target / "bank.bin", raw)
    truth = records(policy, arrays, data.load("route", integer=True))
    atomic_write(target / "cases.bin", truth)
    summary = {
        "seed": seed,
        "role": "route",
        "profiles": selected["names"],
        "method": method,
        "bytes": len(raw),
        "sha256": digest(target / "bank.bin"),
        "vectors": len(truth) // RECORD.size,
        "cases_sha256": digest(target / "cases.bin"),
        "policy": policy,
    }
    write_json(target / "bank.json", summary)
    return summary
