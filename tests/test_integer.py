import struct
from dataclasses import replace

import numpy as np
import pytest
import torch

from armhar import binary, integer
from armhar.export import verification_bytes
from armhar.layout import SCHEDULES, layout
from armhar.model import WIDTHS, ActivityNet


@pytest.mark.parametrize("bits", [4, 6, 8])
def test_all_signed_fields_and_partial_last_byte(bits):
    half = 1 << (bits - 1)
    full = np.arange(-half, half, dtype=np.int16)
    for n in range(4):
        fields = full[n:]
        blob = binary.pack(fields, bits)
        assert len(blob) == (len(fields) * bits + 7) // 8
        np.testing.assert_array_equal(binary.unpack(blob, len(fields), bits), fields)
    for bad in (-half - 1, half):
        with pytest.raises(ValueError):
            binary.pack([bad], bits)
    if bits != 8:
        with pytest.raises(ValueError):
            binary.unpack(b"\xff", 1, bits)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("mask", integer.MASKS.values())
def test_pack_then_infer(width, mask):
    torch.manual_seed(117)
    folded = ActivityNet(width).eval().folded()
    layers = integer.quantize(folded, dict(zip(integer.ELIGIBLE, mask, strict=True)))
    raw, offsets = binary.encode(width, layers)
    assert all(v["weight"] % 16 == 0 for v in offsets.values())
    rng = np.random.default_rng(42)
    x = rng.integers(-127, 128, size=(2, 128, 6), dtype=np.int8)
    result = integer.forward(layers, x)
    decoded = integer.forward(binary.decode(raw), x)
    for name in result:
        np.testing.assert_array_equal(result[name], decoded[name])
    assert verification_bytes(x, decoded).startswith(x[0].tobytes() + result["out"][0].tobytes())


def test_damaged_model_and_invalid_input():
    layers = integer.quantize(ActivityNet("XS").eval().folded(), {})
    raw, offsets = binary.encode("XS", layers)
    for bad in (
        raw[:10],
        raw[:-1],
        raw + b"x",
        b"X" + raw[1:],
        raw[:145] + bytes([raw[145] ^ 1]) + raw[146:],
    ):
        with pytest.raises(ValueError):
            binary.decode(bad)
    for offset in (16, offsets["dw1"]["multiplier"]):
        malformed = bytearray(raw)
        struct.pack_into("<I", malformed, offset, 0)
        struct.pack_into("<I", malformed, 12, binary.checksum(malformed[16:]))
        with pytest.raises(ValueError):
            binary.decode(malformed)
    with pytest.raises(ValueError):
        integer.forward(layers, np.full((1, 128, 6), -128, dtype=np.int8))


def test_signed_ties_and_residual_order():
    u = integer.UNIT
    assert integer.shift(np.array([-3, -1, 0, 1, 3]) * u // 2).tolist() == [-2, -1, 0, 1, 2]
    layers = integer.quantize(ActivityNet("XS").eval().folded(), {})
    for k, l in layers.items():
        layers[k] = replace(
            l,
            weight=np.zeros_like(l.weight),
            bias=np.full_like(l.bias, {"rpw": -1, "pw2": 1}.get(k, 0)),
            mult=np.full_like(l.mult, u // 2 if k == "rpw" else u),
        )
    # A -0.5 residual plus a skip of 1 rounds to +1. Premature rounding would give zero.
    out = integer.forward(layers, np.zeros((1, 128, 6), dtype=np.int8))
    assert np.all(out["rpw"] == 1)
    assert np.all(out["pool"] == 1)


def test_workspace_contract():
    for kind, expected in zip(
        ("compact", "recompute"), ([160, 240, 320, 448], [144, 192, 224, 320]), strict=True
    ):
        assert [layout(w, kind)["bytes"] for w in WIDTHS] == expected
    assert [layout(w, "recompute")["macs"] for w in WIDTHS] == [55638, 112070, 184886, 337318]
    for w in WIDTHS:
        for s in SCHEDULES:
            regions = layout(w, s)["regions"]
            assert all(r["offset"] % 16 == 0 for r in regions.values())
            assert sum(r["padded"] for r in regions.values()) == layout(w, s)["bytes"]
