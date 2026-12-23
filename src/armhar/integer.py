"""Time-major integer reference. The firmware must match every layer exactly."""

from dataclasses import dataclass

import numpy as np

from .data import round_away
from .model import LAYERS

SCALE = 6 / 127
UNIT = 1 << 24
ELIGIBLE = ("pw2", "rpw", "fc1")
MASKS = {"I8": (8, 8, 8), "MIX": (4, 6, 8), "LOW": (4, 4, 4)}


@dataclass(frozen=True)
class Layer:
    bits: int
    weight: np.ndarray
    bias: np.ndarray
    mult: np.ndarray


def scales(net, bits):
    result = {}
    for name in LAYERS:
        w = getattr(net, name).weight.detach().numpy().astype(np.float64)
        peak = np.abs(w.reshape(len(w), -1)).max(axis=1)
        result[name] = np.where(peak == 0, 1, peak / (2 ** (bits.get(name, 8) - 1) - 1))
    return result


def quantize(net, bits, sw=None):
    """Folded CPU model -> matrices with symmetric per-output scaling."""
    if sw is None:
        sw = scales(net, bits)
    layers = {}
    for name in LAYERS:
        op = getattr(net, name)
        n = bits.get(name, 8)
        qmax = 2 ** (n - 1) - 1
        w = op.weight.detach().numpy().astype(np.float64)
        w = w.reshape(len(w), -1)
        scale = sw[name]
        sy = 1 / 256 if name == "out" else SCALE
        qw = round_away(w / scale[:, None]).clip(-qmax, qmax)
        bias = round_away(op.bias.detach().numpy().astype(np.float64) / (SCALE * scale))
        multiplier = round_away(UNIT * SCALE * scale / sy)
        if not all(np.isfinite(x).all() for x in (qw, bias, multiplier)):
            raise ValueError("Nonfinite channel")
        for bi, mi in zip(bias, multiplier, strict=True):
            bound = abs(int(bi)) + w.shape[1] * 127 * qmax
            if bound >= 2**31 or not 0 < int(mi) < 2**31 or bound * int(mi) + 128 * UNIT >= 2**63:
                raise ValueError(f"Unsafe accumulator or zero multiplier at {name}")
        layers[name] = Layer(
            n, qw.astype(np.int8), bias.astype(np.int32), multiplier.astype(np.int32)
        )
    return layers


def shift(product):
    return np.sign(product) * ((np.abs(product) + UNIT // 2) >> 24)


def forward(layers, q):
    if q.dtype != np.int8 or q.ndim != 3 or q.shape[1:] != (128, 6) or np.any(q == -128):
        raise ValueError("Expected prepared signed bytes of shape [batch,128,6] in [-127,127]")
    outputs = {}

    def apply(name, x, skip=None):
        layer = layers[name]
        w = layer.weight.astype(np.int32)
        if name in ("dw1", "dw2", "rdw"):
            left, right, stride = {"dw1": (2, 2, 1), "dw2": (1, 2, 2), "rdw": (1, 1, 1)}[name]
            padded = np.pad(x, ((0, 0), (left, right), (0, 0))).astype(np.int32)
            patches = np.lib.stride_tricks.sliding_window_view(padded, w.shape[1], axis=1)
            acc = np.einsum("ntck,ck->ntc", patches[:, ::stride], w)
        else:
            acc = x.astype(np.int32) @ w.T
        product = (acc + layer.bias).astype(np.int64) * layer.mult
        if skip is not None:
            product += skip.astype(np.int64) * UNIT
        y = shift(product)
        if name == "out":
            outputs["saturations"] = int(np.count_nonzero((y < -32768) | (y > 32767)))
            result = y.clip(-32768, 32767).astype(np.int16)
        else:
            result = y.clip(0, 127).astype(np.int8)
        outputs[name] = result
        return result

    x = q
    for name in LAYERS[:4]:
        x = apply(name, x)
    x = apply("rpw", apply("rdw", x), x)
    outputs["pool"] = ((x.sum(1, dtype=np.int32) + 32) // 64).astype(np.int8)
    apply("out", apply("fc1", outputs["pool"]))
    return outputs


def predict(layers, q, batch=128):
    logits = []
    saturated = 0
    for start in range(0, len(q), batch):
        record = forward(layers, q[start : start + batch])
        logits.append(record["out"])
        saturated += record["saturations"]
    return np.concatenate(logits), saturated
