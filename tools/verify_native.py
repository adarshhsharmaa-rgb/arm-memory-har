"""Exercise each completed development model on Linux and ARM. No ML dependencies."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def run(seed):
    report = {}
    dest = Path(f"runs/native/{seed}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for w in ("XS", "S", "M", "L"):
        for mask in ("I8", "MIX", "LOW"):
            name = f"{w}-{mask}"
            folder = Path(f"runs/development/{w}-{seed}/qat-{mask}")
            path = max(folder.glob("attempt-*/complete.json")).parent
            meta = json.loads((path / "profile.json").read_text())
            sha = hashlib.sha256((path / "model.bin").read_bytes()).hexdigest()
            if meta.get("qat_revision") != 2 or meta["sha256"] != sha or meta["smoke"]:
                raise ValueError("Absent or obsolete fine-tune")
            answer = subprocess.run(
                ["make", "-s", "host-test", "qemu-smoke", f"MODEL={path}", "CASES=128"],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if (
                answer.returncode
                or "ARM PASS windows=128" not in answer.stdout
                or "host PASS" not in answer.stdout
            ):
                raise RuntimeError(answer.stdout)
            report[name] = {"sha256": sha, "result": answer.stdout.strip()}
            temp = dest.with_suffix(".tmp")
            temp.write_text(json.dumps(report, indent=2))
            temp.replace(dest)
            print(seed, name, "PASS", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seeds", nargs="+", type=int, choices=[17, 43, 97])
    for s in p.parse_args().seeds:
        run(s)
