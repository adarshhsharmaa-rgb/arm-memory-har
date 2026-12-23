"""Workspace offsets and arithmetic counts for one prepared window."""

from .model import WIDTHS

SCHEDULES = ("two_buffer", "stream", "compact", "recompute")


def align(n):
    return (n + 15) // 16 * 16


def layout(width, schedule):
    a, b = WIDTHS[width]
    if schedule not in SCHEDULES:
        raise ValueError("Unknown schedule")
    macs = 128 * (30 + 6 * a) + 64 * (5 * a + a * b + 3 * b + b * b) + 32 * b + 192
    if schedule == "two_buffer":
        sizes = {"even": 128 * a, "odd": 128 * a}
    else:
        sizes = {
            "rows": 32 if schedule == "recompute" else 5 * a,
            "skip": 3 * b,
            "temp": max(a, b, 32),
            "sums": b * (4 if schedule == "stream" else 2),
        }
    if schedule == "recompute":
        valid = sum(0 <= 2 * j - 1 + k < 128 for j in range(64) for k in range(5))
        macs += (valid - 128) * (30 + 6 * a)
    offset = 0
    regions = {}
    for name, size in sizes.items():
        regions[name] = {"offset": offset, "bytes": size, "padded": align(size)}
        offset += align(size)
    return {"bytes": offset, "macs": macs, "regions": regions}
