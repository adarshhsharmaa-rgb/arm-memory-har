"""Out-of-fold selection using development participants and simulated grants only."""

from io import BytesIO
from pathlib import Path

import numpy as np

from . import data, integer, logger
from . import routing as rt
from .artifacts import atomic_write, digest, read_json, write_json
from .binary import decode
from .metrics import macro_f1

ROOT = Path("runs/comparison")


def amounts(subjects, stall=20):
    rows = []
    for trace_id in logger.IDS:
        trace = np.array(logger.load_trace(trace_id, stall))
        grants = np.zeros_like(subjects, dtype=np.int32)
        for person in np.unique(subjects):
            selected = subjects == person
            start = (37 * int(person) + 101 * trace_id) % len(trace)
            grants[selected] = trace[(start + np.arange(selected.sum())) % len(trace)]
        rows.append(grants)
    return np.array(rows)


def burst(subjects, trace_id, relaxed=False):
    levels = [2048, 4096, 6144, 8192] if relaxed else [256, 320, 384, 512, 1024, 2048, 4096, 8192]
    result = np.zeros_like(subjects, dtype=np.int32)
    for person in np.unique(subjects):
        rng = np.random.default_rng(np.random.SeedSequence([trace_id, int(person)]))
        index = np.flatnonzero(subjects == person)
        pos = 0
        while pos < len(index):
            level = levels[int(rng.integers(len(levels)))]
            duration = int(rng.integers(8, 33))
            result[index[pos : pos + duration]] = level
            pos += duration
    return result


def cache(seed, folder):
    from .grid import completed

    fit = data.load("fit", integer=True)
    windows = data.load("route", integer=True)
    cuts = rt.cutoffs(fit.x)
    scores = rt.entropy(windows.x)
    records = []
    logits = []
    predictions = []
    for name in rt.PROFILES:
        width, mask = name.split("-")
        path = completed(width, seed, "qat-" + mask)
        if not path:
            raise FileNotFoundError(f"Finish the grid for {name} seed {seed}")
        info = read_json(path / "profile.json")
        raw = (path / "model.bin").read_bytes()
        out, sat = integer.predict(decode(raw), windows.x)
        if sat or info["saturations"]:
            raise ValueError(f"Clipping detected in {name} (seed {seed})")
        records.append(
            {
                "name": name,
                "path": path.as_posix(),
                "sha256": info["sha256"],
                "bytes": len(raw),
                "stop_macro_f1": info["stop"]["macro_f1"],
            }
        )
        logits.append(out)
        predictions.append(out.argmax(1))
    arrays = {
        "pred": np.array(predictions, dtype=np.int8),
        "logits": np.array(logits),
        "entropy": scores,
        "bin": np.searchsorted(cuts, scores),
        "row": windows.row,
        "y": windows.y,
        "subject": windows.subject,
        "grants": amounts(windows.subject),
        "fit_counts": np.bincount(fit.y, minlength=6),
    }
    buf = BytesIO()
    np.savez(buf, **arrays)
    atomic_write(folder / "route.npz", buf.getvalue())
    meta = {
        "profiles": records,
        "cuts": cuts,
        "seed": seed,
        "role": "route",
        "workload": logger.LABEL,
        "input": digest(data.DATA / "manifest.json"),
        "trace": digest(logger.ROOT / "manifest.json"),
        "route": digest(folder / "route.npz"),
    }
    write_json(folder / "inputs.json", meta)
    return meta, arrays


def load_cache(folder):
    meta = read_json(folder / "inputs.json")
    checks = {
        "input": data.DATA / "manifest.json",
        "trace": logger.ROOT / "manifest.json",
        "route": folder / "route.npz",
    }
    if any(digest(path) != meta[key] for key, path in checks.items()):
        raise ValueError("Development inputs changed. Rebuild the comparison.")
    with np.load(folder / "route.npz", allow_pickle=False) as f:
        return meta, dict(f)


class Search:
    def __init__(self, meta, arrays):
        self.sizes = [r["bytes"] for r in meta["profiles"]]
        self.arrays = arrays
        self.y = arrays["y"]
        self.pred = arrays["pred"]
        self.bins = arrays["bin"]
        self.subject = arrays["subject"]
        self.people = np.unique(self.subject)
        self.grants = arrays["grants"]
        self.n_bins = len(meta["cuts"]) + 1
        self.folds = [self.quality(self.subject != person) for person in self.people]
        self.all = self.quality(np.ones(len(self.subject), bool))
        self.cached = {}
        self.rows = [np.flatnonzero(self.subject == person) for person in self.people]

    def quality(self, selected):
        return rt.quality(
            self.y[selected],
            self.pred[:, selected],
            self.bins[selected],
            self.arrays["fit_counts"],
            self.n_bins,
        )

    def score(self, policies, grants=None):
        if grants is None:
            grants = self.grants
        # Many penalties and banks give identical actions on observed grant levels.
        levels, inverse = np.unique(grants.ravel(), return_inverse=True)
        inverse = inverse.reshape(grants.shape)
        lut = np.stack(
            [rt.lookup(p, levels[:, None], np.arange(self.n_bins)[None, :]) for p in policies]
        )
        if lut.shape[-1] == 1:
            lut = np.repeat(lut, self.n_bins, axis=-1)
        key = (grants is self.grants, lut.tobytes()) if grants is self.grants else None
        if key in self.cached:
            return self.cached[key]
        codes = np.empty(grants.shape, dtype=np.int16)
        per_person = []
        for i, ids in enumerate(self.rows):
            row = lut[i if len(policies) > 1 else 0]
            act = row[inverse[:, ids], self.bins[ids]]
            codes[:, ids] = act
            pred = np.where(act < 0, 6, self.pred[act // 4, ids])
            vec = 7 * self.y[ids] + pred
            cm = np.bincount(
                (vec + 42 * np.arange(len(grants))[:, None]).ravel(), minlength=42 * len(grants)
            )
            per_person.append([macro_f1(m) for m in cm.reshape(-1, 6, 7)])
        result = {
            "macro_f1": float(np.mean(per_person)),
            "macs": float(rt.COST[codes].mean()),
            "missed": int((codes < 0).sum()),
            "per_person": np.mean(per_person, axis=1).tolist(),
        }
        if key is not None:
            self.cached[key] = result
        return result

    def search(
        self, mode="joint", family="adaptive", int8=False, cap=rt.BANK, extra=0, limit=rt.MAC_LIMIT
    ):
        ranked = []
        counters = {"candidates": 0, "over_bank": 0, "missed": 0, "over_cost": 0, "refit_failed": 0}
        grants = self.grants + extra if extra else self.grants
        for bank in rt.banks():
            if mode == "fixed" and len(bank) != 1 or int8 and any(i % 3 != 0 for i in bank):
                continue
            for penalty in rt.PENALTIES if len(bank) > 1 else (0.0,):
                counters["candidates"] += 1
                tables = [rt.table(bank, q, penalty, self.sizes, mode, family) for q in self.folds]
                total = rt.bank_size(tables[0], self.sizes)
                if total > cap:
                    counters["over_bank"] += 1
                    continue
                if tables[0]["levels"][0] > int(grants.min()):
                    counters["missed"] += 1
                    continue
                score = self.score(tables, grants)
                if score["missed"]:
                    counters["missed"] += 1
                    continue
                if score["macs"] > limit:
                    counters["over_cost"] += 1
                    continue
                names = [rt.PROFILES[i] for i in bank]
                rank = (-score["macro_f1"], score["macs"], total, len(bank), names, penalty)
                ranked.append((rank, score, tables))
        for rank, score, tables in sorted(ranked, key=lambda r: r[0]):
            p = tables[0]
            final = rt.table(p["bank"], self.all, p["penalty"], self.sizes, mode, family)
            refit = self.score([final], grants)
            if refit["missed"] or refit["macs"] > limit:
                counters["refit_failed"] += 1
                continue
            return {
                "eligible": True,
                "names": rank[4],
                "bank_bytes": rank[2],
                "oof": score,
                "refit": refit,
                "policy": final,
                "folds": tables,
                "checks": counters,
            }
        return {"eligible": False, "checks": counters}

    def run(self):
        methods = {}
        for name, args in {
            "fixed": ("fixed",),
            "joint": ("joint",),
            "memory": ("memory",),
            "input": ("input",),
            "fixed_i8": ("fixed", "adaptive", True),
            "joint_i8": ("joint", "adaptive", True),
            "fixed_compact": ("fixed", "compact"),
            "joint_compact": ("joint", "compact"),
            "fixed_stream": ("fixed", "stream"),
            "joint_stream": ("joint", "stream"),
            "fixed_two": ("fixed", "two_buffer"),
            "joint_two": ("joint", "two_buffer"),
        }.items():
            methods[name] = self.search(*args)
        reference = methods["joint"]
        if not reference["eligible"]:
            raise ValueError("No feasible joint policy")
        target = reference["oof"]["macro_f1"] - 0.005
        curve = []
        for extra in range(0, 513, 16):
            choice = self.search("fixed", extra=extra)
            curve.append(
                {
                    "extra": extra,
                    "names": choice.get("names", []),
                    "score": choice["oof"]["macro_f1"] if choice["eligible"] else None,
                }
            )
        cross = next(
            (r["extra"] for r in curve if r["score"] is not None and r["score"] >= target), None
        )

        def info(q):
            return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in q.items()}

        return {
            "methods": methods,
            "curve": curve,
            "crossover": cross,
            "support": info(self.all),
            "fold_quality": [info(q) for q in self.folds],
            "people": self.people.tolist(),
            "budgets": {"bank": rt.BANK, "macs": rt.MAC_LIMIT, "profiles": 3},
        }


def compare(seed, root=ROOT):
    folder = root / str(seed)
    meta, arrays = cache(seed, folder)
    results = Search(meta, arrays).run()
    results.update(
        seed=seed, mode=logger.LABEL, split="route", inputs=digest(folder / "inputs.json")
    )
    write_json(folder / "results.json", results)
    return {
        key: {"models": item["names"], "f1": item["oof"]["macro_f1"], "macs": item["oof"]["macs"]}
        for key, item in results["methods"].items()
        if key in ("fixed", "joint", "memory")
    }
