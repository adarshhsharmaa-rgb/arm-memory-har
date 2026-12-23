"""Little-endian model format. All offsets are relative to byte zero."""

import struct

import numpy as np

from .integer import Layer
from .layout import align
from .model import LAYERS, WIDTHS

HEADER = struct.Struct("<4sBBBBII")
DESCRIPTOR = struct.Struct("<IIIBBBB")
PREFIX = HEADER.size + len(LAYERS) * DESCRIPTOR.size


def checksum(raw):
    value = 2166136261
    for b in raw:
        value = ((value ^ b) * 16777619) & 0xFFFFFFFF
    return value


def pack(values, bits):
    flat = np.asarray(values).ravel()
    if bits not in (4, 6, 8) or flat.dtype.kind not in "iu":
        raise ValueError("Expected integer fields of 4, 6 or 8 bits")
    half = 1 << (bits - 1)
    if np.any(flat < -half) or np.any(flat >= half):
        raise ValueError("Signed field out of range")
    # Low bits of each signed byte form a continuous little-endian bit stream.
    fields = np.unpackbits(flat.astype(np.uint8)[:, None], axis=1, bitorder="little")
    return np.packbits(fields[:, :bits], bitorder="little").tobytes()


def unpack(payload, count, bits):
    if bits not in (4, 6, 8) or count < 0 or len(payload) != (count * bits + 7) // 8:
        raise ValueError("Invalid packed length")
    stream = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="little")
    if stream[count * bits :].any():
        raise ValueError("Nonzero padding")
    u = np.packbits(stream[: count * bits].reshape(count, bits), axis=1, bitorder="little").ravel()
    sign = 1 << (bits - 1)
    return ((u ^ sign).astype(np.int16) - sign).astype(np.int8)


def shapes(a, b):
    return ((6, 5), (a, 6), (a, 5), (b, a), (b, 3), (b, b), (32, b), (6, 32))


def encode(width, layers):
    a, b = WIDTHS[width]
    buf = bytearray(PREFIX)

    def append(payload):
        start = len(buf)
        buf.extend(payload)
        buf.extend(bytes(align(len(buf)) - len(buf)))
        return start

    offsets = {}
    for i, name in enumerate(LAYERS):
        layer = layers[name]
        rows, cols = layer.weight.shape
        w = append(pack(layer.weight, layer.bits))
        bias = append(layer.bias.astype("<i4").tobytes())
        mult = append(layer.mult.astype("<i4").tobytes())
        DESCRIPTOR.pack_into(buf, 16 + 16 * i, w, bias, mult, layer.bits, rows, cols, 0)
        offsets[name] = {
            "weight": w,
            "bias": bias,
            "multiplier": mult,
            "shape": [rows, cols],
            "bits": layer.bits,
        }
    HEADER.pack_into(buf, 0, b"HAR1", 1, a, b, len(LAYERS), len(buf), checksum(buf[16:]))
    return bytes(buf), offsets


def decode(raw):
    if len(raw) < PREFIX:
        raise ValueError("Short header")
    magic, schema, a, b, n, length, check = HEADER.unpack_from(raw)
    if (
        magic != b"HAR1"
        or schema != 1
        or (a, b) not in WIDTHS.values()
        or n != len(LAYERS)
        or length != len(raw)
        or check != checksum(raw[16:])
    ):
        raise ValueError("Invalid model header or checksum")
    cursor = PREFIX
    layers = {}
    for i, name in enumerate(LAYERS):
        w, bias, mult, bits, rows, cols, flag = DESCRIPTOR.unpack_from(raw, 16 + 16 * i)
        size = (rows * cols * bits + 7) // 8
        if (
            (rows, cols) != shapes(a, b)[i]
            or flag
            or bits not in (4, 6, 8)
            or (i not in (3, 5, 6) and bits != 8)
            or w != cursor
            or bias != align(w + size)
            or mult != align(bias + 4 * rows)
        ):
            raise ValueError(f"Bad descriptor {name}")
        cursor = align(mult + 4 * rows)
        if cursor > len(raw):
            raise ValueError("Short payload")
        weight = unpack(raw[w : w + size], rows * cols, bits).reshape(rows, cols)
        block = Layer(
            bits,
            weight,
            np.frombuffer(raw, "<i4", rows, bias),
            np.frombuffer(raw, "<i4", rows, mult),
        )
        if np.any(block.mult <= 0) or np.any(
            np.abs(block.bias.astype(np.int64)) + cols * 127 * 128 >= 2**31
        ):
            raise ValueError("Unusable requantization parameters")
        layers[name] = block
    if cursor != len(raw):
        raise ValueError("Trailing payload")
    return layers
