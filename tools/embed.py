"""Embed one deployment and a bounded test subset. Python standard library only."""

import argparse
import hashlib
import json
from pathlib import Path


def emit(source, dest, count):
    doc = json.loads((source / "bank.json").read_text())
    bank = (source / "bank.bin").read_bytes()
    rows = (source / "cases.bin").read_bytes()
    if (
        hashlib.sha256(bank).hexdigest() != doc["sha256"]
        or hashlib.sha256(rows).hexdigest() != doc["cases_sha256"]
    ):
        raise ValueError("Bank or test data changed")
    if not 1 <= count <= min(128, len(rows) // 785):
        raise ValueError("Choose 1 to 128 cases")

    def words(data):
        return ",".join(map(str, data))

    # Keep boundary cases. Include uniformly spaced development rows in the second half.
    ids = list(range((count + 1) // 2)) + [
        128 + i * (len(rows) // 785 - 128) // (count // 2) for i in range(count // 2)
    ]
    samples = ",".join("{" + words(rows[i * 785 : (i + 1) * 785]) + "}" for i in ids)
    (dest / "linked.h").write_text(
        f"#define NMODELS {len(doc['profiles'])}\n"
        f'static const uint8_t __attribute__((section(".bank"),aligned(16))) data_bank[{len(bank)}]={{'
        + words(bank)
        + "};\n"
        f"static const uint8_t records[{count}][785]={{" + samples + "};\n"
        f"#define RECORDS {count}\n",
        encoding="ascii",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("count", type=int)
    args = parser.parse_args()
    emit(args.source, args.dest, args.count)
