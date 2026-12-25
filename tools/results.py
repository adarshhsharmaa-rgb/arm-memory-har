"""Produce a local development table. Check model provenance against native verification."""

import csv
import io
from pathlib import Path

from armhar.artifacts import atomic_write, read_json, write_json
from armhar.experiment import ROOT, load_cache


def report():
    output = io.StringIO()
    table = csv.writer(output)
    table.writerow(
        ["seed", "policy", "eligible", "profiles", "OOF macro-F1", "MACs", "bank bytes", "rejected"]
    )
    checks = {}
    for seed in (17, 43, 97):
        folder = ROOT / str(seed)
        meta, _ = load_cache(folder)
        summary = read_json(folder / "results.json")
        evidence = Path(f"runs/native/{seed}.json")
        refs = read_json(evidence) if evidence.is_file() else {}
        verified = [
            p["name"]
            for p in meta["profiles"]
            if refs.get(p["name"], {}).get("sha256") == p["sha256"]
        ]
        checks[str(seed)] = {"verified": verified, "crossover_bytes": summary["crossover"]}
        for name, item in summary["methods"].items():
            if item["eligible"]:
                result = item["oof"]
                table.writerow(
                    [
                        seed,
                        name,
                        True,
                        " ".join(item["names"]),
                        result["macro_f1"],
                        result["macs"],
                        item["bank_bytes"],
                        result["missed"],
                    ]
                )
            else:
                table.writerow([seed, name, False, "", "", "", "", ""])
    atomic_write(ROOT / "development.csv", output.getvalue().encode())
    write_json(
        ROOT / "verification.json",
        {"split": "route", "native": checks, "physical_board": False, "test_scored": False},
    )
    print("Verified profiles per seed", [len(c["verified"]) for c in checks.values()])


if __name__ == "__main__":
    report()
