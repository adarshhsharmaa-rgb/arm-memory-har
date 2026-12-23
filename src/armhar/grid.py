"""Run or resume the finite development experiment one complete stage at a time."""

from pathlib import Path

from . import data
from .artifacts import digest, read_json, write_json
from .export import convert
from .integer import MASKS
from .model import WIDTHS
from .qat import fine_tune, sanity
from .training import latest, run_folder, train

SEEDS = (17, 43, 97)


def completed(width, seed, stage, root=Path("runs"), folder=data.DATA):
    group = run_folder(width, seed, False, stage, root)
    try:
        path = latest(group)
    except FileNotFoundError:
        return None
    meta = read_json(path / "complete.json")
    if meta["smoke"]:
        raise ValueError("Unexpected smoke checkpoint")
    if stage == "fp32":
        if (
            meta["data"] != digest(folder / "manifest.json")
            or digest(path / "best.pt") != meta["best_sha256"]
        ):
            raise ValueError(f"Invalid training cache {path}")
    else:
        info = read_json(path / "profile.json")
        if stage.startswith("qat-") and info.get("qat_revision") != 2:
            return None
        parent = read_json(latest(run_folder(width, seed, False, root=root)) / "complete.json")
        if (
            info["checkpoint"] != parent["best_sha256"]
            or info["normalization"] != digest(folder / "manifest.json")
            or info["width"] != width
            or info["seed"] != seed
            or stage != info["stage"] + "-" + info["mask"]
            or info["smoke"]
            or digest(path / "model.bin") != meta["sha256"]
            or info["sha256"] != meta["sha256"]
        ):
            raise ValueError(f"Invalid export cache {path}")
    return path


def run(seeds=SEEDS, widths=tuple(WIDTHS), root=Path("runs"), folder=data.DATA):
    out = root / "development"
    write_json(out / "baselines.json", sanity(folder))
    summary = []
    for seed in seeds:
        for width in widths:
            stages = ["fp32", *("ptq-" + k for k in MASKS), *("qat-" + k for k in MASKS)]
            for stage in stages:
                group = run_folder(width, seed, False, stage, root)
                if not completed(width, seed, stage, root, folder):
                    stage_type, _, mask = stage.partition("-")
                    fn = {"fp32": train, "ptq": convert, "qat": fine_tune}[stage_type]
                    args = [width, seed] + ([mask] if mask else [])
                    try:
                        fn(*args, folder=folder, root=root)
                    except Exception as exc:
                        write_json(group / "failure.json", {"stage": stage, "error": str(exc)})
                        raise
                path = completed(width, seed, stage, root, folder)
                item = read_json(path / "complete.json")
                f1 = item["stop_macro_f1"]
                summary.append(
                    {
                        "seed": seed,
                        "width": width,
                        "stage": stage,
                        "path": path.relative_to(root).as_posix(),
                        "stop_macro_f1": f1,
                        "hash": item.get("sha256", item.get("best_sha256")),
                    }
                )
                print(f"{width}-{seed} {stage} stop F1={f1:.4f}", flush=True)
                write_json(
                    out / f"ledger-{width}-{seed}.json",
                    [r for r in summary if r["width"] == width and r["seed"] == seed],
                )
    return {"completed": len(summary), "seeds": list(seeds), "widths": list(widths)}
