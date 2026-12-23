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
    return root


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
