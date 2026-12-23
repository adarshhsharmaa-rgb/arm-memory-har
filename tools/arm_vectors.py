"""Select evenly spaced records for a boot smoke test. Runs with Linux stdlib only."""

import argparse
import struct
from pathlib import Path


def array(row):
    return "{" + ",".join(map(str, row)) + "}"


def emit(path, count):
    raw = (path / "model.bin").read_bytes()
    a, b = raw[5:7]
    stride = 768 + 12 + 768 + 128 * a + 64 * a + 3 * 64 * b + b + 32
    data = (path / "vectors.bin").read_bytes()
    n, rem = divmod(len(data), stride)
    if rem or not 1 <= count <= n:
        raise ValueError("Invalid vector records")
    offsets = [i * (n - 1) // max(count - 1, 1) * stride for i in range(count)]
    x = [array(struct.unpack_from("768b", data, i)) for i in offsets]
    logits = [array(struct.unpack_from("<6h", data, i + 768)) for i in offsets]
    return (
        f"#define CASES {count}\n"
        "static const int8_t windows[CASES][768]={" + ",\n".join(x) + "};\n"
        "static const int16_t expected[CASES][6]={" + ",\n".join(logits) + "};\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    args.target.write_text(emit(args.source, args.count), encoding="ascii")
