"""Project commands. All outputs stay local under data/ or runs/."""

import argparse
import json
from pathlib import Path

from . import data
from .artifacts import write_json


def prepare(args):
    parts = data.read_development(args.archive, args.config)
    card = data.save_development(parts, data.DATA, data.ARCHIVE_SHA)
    return {
        "rows": {k: v["rows"] for k, v in card["roles"].items()},
        "manifest": str(data.DATA / "manifest.json"),
        "test_scored": False,
    }


def parser():
    root = argparse.ArgumentParser(prog="armhar")
    commands = root.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare", help="Validate and prepare UCI HAR development windows")
    p.add_argument("--archive", type=Path, default=Path("data/raw/uci240.zip"))
    p.add_argument("--dataset", choices=["uci"], default="uci")
    p.add_argument("--config", type=Path, help="Optional extra split and hash checks")
    p.set_defaults(run=prepare)
    p = commands.add_parser("overfit", help="Check that XS can memorize one small batch")
    p.add_argument("--seed", type=int, default=17)
    p.set_defaults(run=diagnose)
    p = commands.add_parser("train", help="Train one floating-point network")
    p.add_argument("--dataset", choices=["uci"], default="uci")
    p.add_argument("--width", choices=["XS", "S", "M", "L"], default="XS")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--smoke", action="store_true", help="One diagnostic epoch on 32 windows")
    p.set_defaults(run=fit_model)
    p = commands.add_parser("export", help="Pack a trained network for the firmware")
    p.add_argument("--width", choices=["XS", "S", "M", "L"], default="XS")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--mask", choices=["I8", "LOW", "MIX"], default="I8")
    p.add_argument("--dataset", choices=["uci"], default="uci")
    p.add_argument("--qat", action="store_true", help="Fine-tune an existing direct export")
    p.set_defaults(run=export_weights)
    p = commands.add_parser("grid", help="Train and export missing full development models")
    p.add_argument("--seeds", nargs="+", type=int, choices=[17, 43, 97], default=[17, 43, 97])
    p.add_argument(
        "--widths", nargs="+", choices=["XS", "S", "M", "L"], default=["XS", "S", "M", "L"]
    )
    p.set_defaults(run=grid)
    p = commands.add_parser("compare", help="Select policies using the route participants")
    p.add_argument("--seeds", type=int, nargs="+", choices=[17, 43, 97], default=[17, 43, 97])
    p.set_defaults(run=compare)
    p = commands.add_parser("package", help="Create firmware banks and replay records")
    p.add_argument("--seeds", nargs="+", type=int, choices=[17, 43, 97], default=[17, 43, 97])
    p.set_defaults(run=package)
    return root


def package(args):
    from .deploy import package

    return {
        f"{s}-{m}": package(s, m)["bytes"] for s in args.seeds for m in ("fixed", "memory", "joint")
    }


def compare(args):
    from .experiment import compare

    return {str(seed): compare(seed) for seed in args.seeds}


def grid(args):
    from .grid import run

    return run(args.seeds, args.widths)


def export_weights(args):
    if args.qat:
        from .qat import fine_tune

        return fine_tune(args.width, args.seed, args.mask, args.smoke)
    from .export import convert

    return convert(args.width, args.seed, args.mask, args.smoke)


def diagnose(args):
    from .training import overfit

    return overfit(args.seed)


def fit_model(args):
    from .training import train

    return train(args.width, args.seed, args.smoke)


def main():
    args = parser().parse_args()
    try:
        result = {"command": args.command, "ok": True, **args.run(args)}
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        result = {"command": args.command, "ok": False, "error": str(exc)}
    write_json(Path("runs") / f"latest-{args.command}.json", result)
    print(json.dumps(result, indent=2))
    return int(not result["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
