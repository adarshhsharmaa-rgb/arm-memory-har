"""A finite family of policies. A table cell encodes 4 * profile index + schedule."""

from itertools import combinations, product

import numpy as np

from .layout import SCHEDULES, align, layout
from .spec import MASKS, WIDTHS

PROFILES = tuple(f"{w}-{m}" for w in WIDTHS for m in MASKS)
PENALTIES = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16)
BANK = 10240
MAC_LIMIT = 185000
HIST = [0] + [int(np.floor(-1024 * (c / 128) * np.log2(c / 128) + 0.5)) for c in range(1, 129)]
COST = np.array([layout(p.split("-")[0], s)["macs"] for p in PROFILES for s in SCHEDULES] + [0])
NEED = np.array([layout(p.split("-")[0], s)["bytes"] for p in PROFILES for s in SCHEDULES] + [0])
FAMILIES = {
    "adaptive": (2, 3),
    "compact": (2,),
    "recompute": (3,),
    "stream": (1,),
    "two_buffer": (0,),
}


def entropy(x):
    if x.dtype != np.int8 or x.ndim != 3 or x.shape[1:] != (128, 6) or np.any(x == -128):
        raise ValueError("Expected valid int8 windows")
    bins = (x.transpose(0, 2, 1).astype(np.int16) + 128) >> 4
    offsets = np.arange(len(x) * 6).reshape(len(x), 6, 1) * 16
    counts = np.bincount((bins + offsets).ravel(), minlength=len(x) * 96).reshape(len(x), 96)
    return np.minimum((np.asarray(HIST)[counts].sum(1) + 3) // 6, 4096)


def cutoffs(x):
    return np.unique(np.quantile(entropy(x), [1 / 3, 2 / 3], method="nearest")).tolist()


def banks():
    for size in (1, 2, 3):
        for widths in combinations(range(len(WIDTHS)), size):
            for masks in product(range(len(MASKS)), repeat=size):
                yield tuple(w * 3 + m for w, m in zip(widths, masks, strict=True))


def quality(y, predicted, bins, fit_counts, n_bins):
    counts = np.bincount(y, minlength=6)
    weights = 1 / np.where(counts > 0, counts, fit_counts)
    correct = predicted == y
    global_score = np.average(correct, axis=1, weights=weights[y])
    local = []
    support = []
    for k in range(n_bins):
        subset = bins == k
        n = int(subset.sum())
        support.append(n)
        h = (
            np.average(correct[:, subset], axis=1, weights=weights[y[subset]])
            if n
            else global_score
        )
        local.append((n * h + 100 * global_score) / (n + 100))
    return {
        "global": global_score,
        "local": np.array(local),
        "support": support,
        "classes": counts.tolist(),
    }


def levels(bank, family):
    return sorted({int(NEED[4 * i + s]) for i in bank for s in FAMILIES[family]})


def action(i, grant, family="adaptive"):
    for s in FAMILIES[family]:
        code = 4 * i + s
        if NEED[code] <= grant:
            return code
    return -1


def choose(bank, grant, q, penalty, sizes, family="adaptive", ignore_grant=False):
    available = [action(i, 16384 if ignore_grant else grant, family) for i in bank]

    def rank(code):
        i = code // 4
        return (
            -(q[i] - penalty * int(COST[code]) / 100000),
            int(COST[code]),
            int(NEED[code]),
            sizes[i],
            PROFILES[i],
        )

    code = min((c for c in available if c >= 0), key=rank, default=-1)
    return code if NEED[code] <= grant else -1


def table(bank, stats, penalty, sizes, mode="joint", family="adaptive"):
    if not bank or len(set(bank)) != len(bank) or len({i // 3 for i in bank}) != len(bank):
        raise ValueError("A bank requires distinct widths")
    thresholds = levels(bank, family)
    probs = stats["local"] if mode in ("joint", "input") and len(bank) > 1 else [stats["global"]]
    cells = [
        [choose(bank, g, p, penalty, sizes, family, mode == "input") for p in probs]
        for g in thresholds
    ]
    return {
        "bank": list(bank),
        "levels": thresholds,
        "cells": cells,
        "family": family,
        "mode": mode,
        "penalty": penalty,
    }


def lookup(policy, grants, bins):
    row = np.searchsorted(policy["levels"], grants, side="right") - 1
    cells = np.asarray(policy["cells"], dtype=np.int16)
    col = bins if cells.shape[1] > 1 else 0
    return np.where(row < 0, -1, cells[row, col])


def bank_size(policy, sizes):
    n = len(policy["bank"])
    bins = len(policy["cells"][0])
    # Header, six means and scales, one descriptor per model, optional entropy and routing data.
    dynamic = (262 if bins > 1 else 0) + len(policy["levels"]) * (2 + bins) if n > 1 else 0
    return 64 + 16 * n + align(dynamic) + sum(sizes[i] for i in policy["bank"])
