"""Read-only development replay. The live decision uses the stored policy and cached scores."""

import csv
import io

import numpy as np

from . import data
from . import routing as rt
from .artifacts import digest, read_json
from .experiment import ROOT, burst, load_cache
from .layout import SCHEDULES, layout
from .metrics import scores

# Keep class indices aligned with the original UCI labels used by the firmware.
ACTIVITY_NAMES = {
    "WALKING": "Level Walking",
    "WALKING_UPSTAIRS": "Stair Ascent",
    "WALKING_DOWNSTAIRS": "Stair Descent",
    "SITTING": "Seated Posture",
    "STANDING": "Standing Posture",
    "LAYING": "Recumbent Posture",
}
LABELS = tuple(ACTIVITY_NAMES[label] for label in data.LABELS)
PREDICTION_COLUMNS = (*LABELS, "Rejected")
MODES = ("Logger", "Burst", "Steady", "Manual")


def load(seed, root=ROOT):
    folder = root / str(seed)
    meta, arrays = load_cache(folder)
    info = read_json(folder / "results.json")
    if info["inputs"] != digest(folder / "inputs.json") or info["split"] != "route":
        raise ValueError("Comparison belongs to another split")
    for k in ("joint", "fixed", "memory"):
        bank = read_json(folder / k / "bank.json")
        if bank["policy"] != info["methods"][k]["policy"] or bank["sha256"] != digest(
            folder / k / "bank.bin"
        ):
            raise ValueError(f"Repackage the {k} bank")
    source = data.load("route")
    if not np.array_equal(source.row, arrays["row"]):
        raise ValueError("Mismatched replay IDs")
    return meta, arrays, info, source.x


def allowances(arrays, mode, trace_id, manual=256):
    if mode == "Logger":
        return arrays["grants"][trace_id - 501]
    if mode == "Burst":
        return burst(arrays["subject"], trace_id)
    if mode == "Steady":
        return np.full(len(arrays["row"]), 16384)
    if mode == "Manual" and 0 <= manual <= 16384:
        return np.full(len(arrays["row"]), manual)
    raise ValueError("Unknown workload or invalid grant")


def describe(code):
    if code < 0:
        return "No fit", "Rejected"
    return rt.PROFILES[code // 4], SCHEDULES[code % 4].replace("_", " ").title()


def evaluate(arrays, policy, grants):
    codes = rt.lookup(policy, grants, arrays["bin"])
    indices = np.arange(len(codes))
    pred = np.where(codes < 0, -1, arrays["pred"][codes // 4, indices])
    return codes, pred


def stats(arrays, codes, pred, ids):
    choices = codes[ids]
    summary = scores(arrays["y"][ids], pred[ids], arrays["subject"][ids])
    changes = (choices[1:] != choices[:-1]) & (np.diff(arrays["subject"][ids]) == 0)
    summary.update(
        switches=int(changes.sum()),
        mean_macs=float(rt.COST[choices].mean()),
        coverage=float((choices >= 0).mean()),
    )
    return summary


def regions(code):
    if code < 0:
        return []
    width = rt.PROFILES[code // 4].split("-")[0]
    areas = layout(width, SCHEDULES[code % 4])["regions"]
    return [
        {
            "Region": k,
            "Start (B)": v["offset"],
            "Payload (B)": v["bytes"],
            "Reserved (B)": v["padded"],
        }
        for k, v in areas.items()
    ]


def csv_file(arrays, grants, codes, pred, ids):
    buf = io.StringIO()
    out = csv.writer(buf)
    out.writerow(
        [
            "subject",
            "row",
            "actual",
            "predicted",
            "model",
            "schedule",
            "grant_B",
            "scratch_B",
            "MACs",
            "entropy_q12",
        ]
    )
    for i in ids:
        code = codes[i]
        out.writerow(
            [
                arrays["subject"][i],
                arrays["row"][i],
                LABELS[arrays["y"][i]],
                LABELS[pred[i]] if pred[i] >= 0 else "NO_FIT",
                *describe(code),
                grants[i],
                rt.NEED[code],
                rt.COST[code],
                arrays["entropy"][i],
            ]
        )
    return buf.getvalue()
