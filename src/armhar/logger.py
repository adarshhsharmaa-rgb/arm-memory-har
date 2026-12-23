"""A deterministic 50 Hz producer and delayed 115200-baud FIFO drain."""

from collections import Counter
from math import ceil
from pathlib import Path
from struct import Struct

from .artifacts import digest, read_json, write_json

ROOT = Path("runs/logger")
IDS = tuple(range(501, 506))
POOL = 16384
CAPACITY = 1008
FRAME = Struct("<4I")
LABEL = "software_emulated_exploratory"


def frame(sequence):
    # Deterministic dummy sensor payload, independent of recognition windows.
    value = (sequence * 2654435761) & 0xFFFFFFFF
    return FRAME.pack(sequence, value, sequence ^ value, ~value & 0xFFFFFFFF)


def simulate(trace_id, stall=20, steps=1024):
    """One tick is 20 ms. In-flight bytes remain owned until completion."""
    if not 0 <= stall <= 20 or steps < 1:
        raise ValueError("Use a service pause of 0 to 20 s and a positive length")
    memory = bytearray(POOL)
    phase = 7 * trace_id % 60
    rows = []
    latencies = []
    n = sent = drained = arrived = peak = copies = 0
    end = 3000 + (steps - 1) * 64
    tick = 0
    while tick <= end or n:
        # Even 12 frames of 160 bits each complete within a single 20 ms tick.
        if sent:
            for i in range(sent):
                off = POOL - 16 * (i + 1)
                if memory[off : off + 16] != frame(drained):
                    raise RuntimeError(f"Out of order or damaged frame {drained}")
                time = (tick - 1 - drained) * 20000 + ceil((i + 1) * 160 * 1e6 / 115200)
                latencies.append(time)
                drained += 1
            if n > sent:
                start = POOL - n * 16
                memory[start + 16 * sent :] = memory[start : POOL - 16 * sent]
                copies += 16 * (n - sent)
            n -= sent
            sent = 0
        if tick <= end:
            if n >= CAPACITY:
                raise RuntimeError("FIFO overflow")
            n += 1
            start = POOL - 16 * n
            memory[start : start + 16] = frame(tick)
            arrived += 1
            peak = max(peak, n)
        if tick % 5 == 0 and (tick > end or (tick + phase * 50) % 3000 >= 50 * stall):
            sent = min(n, 12)
        if 3000 <= tick <= end and (tick - 3000) % 64 == 0:
            pages = (n + 15) // 16
            grant = (POOL - 16 * n) & ~255
            if grant != POOL - 256 * pages or arrived - drained != n:
                raise RuntimeError("Grant accounting error")
            rows.append(
                {
                    "step": len(rows),
                    "us": tick * 20000,
                    "pages": pages,
                    "pending": n,
                    "grant": grant,
                    "arrived": arrived,
                    "drained": drained,
                    "dropped": 0,
                    "in_flight": sent,
                    "oldest_us": max(0, (tick - drained) * 20000),
                    "integrity": True,
                }
            )
        tick += 1
    if arrived != drained or len(rows) != steps:
        raise RuntimeError("Incomplete simulated trace")
    return {
        "mode": LABEL,
        "id": trace_id,
        "phase": phase,
        "pause": stall,
        "peak_records": peak,
        "arrived": arrived,
        "drained": drained,
        "dropped": 0,
        "bytes_moved": copies,
        "p95_us": sorted(latencies)[ceil(0.95 * len(latencies)) - 1],
        "max_us": max(latencies),
        "rows": rows,
    }


def build(root=ROOT):
    summary = {"mode": LABEL, "source": digest(Path(__file__)), "controls": {}}
    for stall in (0, 12, 19, 20):
        grants = Counter()
        traces = []
        for trace_id in IDS:
            trace = simulate(trace_id, stall)
            path = root / f"pause-{stall}-{trace_id}.json"
            write_json(path, trace)
            grants.update(r["grant"] for r in trace["rows"])
            traces.append(
                {**{k: v for k, v in trace.items() if k != "rows"}, "sha256": digest(path)}
            )
        summary["controls"][str(stall)] = {
            "histogram": dict(grants),
            "min": min(grants),
            "max": max(grants),
            "steps": sum(grants.values()),
            "M_recompute": sum(n for g, n in grants.items() if 224 <= g < 320),
            "L_unavailable": sum(n for g, n in grants.items() if g < 320),
            "traces": traces,
        }
    write_json(root / "manifest.json", summary)
    return {
        k: {x: v[x] for x in ("steps", "min", "max", "M_recompute", "L_unavailable")}
        for k, v in summary["controls"].items()
    }


def load_trace(trace_id, stall=20, root=ROOT):
    manifest = read_json(root / "manifest.json")
    if manifest["mode"] != LABEL or manifest["source"] != digest(Path(__file__)):
        raise ValueError("Regenerate logger traces")
    path = root / f"pause-{stall}-{trace_id}.json"
    ref = manifest["controls"][str(stall)]["traces"][IDS.index(trace_id)]
    if digest(path) != ref["sha256"]:
        raise ValueError("Logger trace changed")
    return [v["grant"] for v in read_json(path)["rows"]]


if __name__ == "__main__":
    print(build())
