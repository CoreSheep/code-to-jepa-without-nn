"""Open one frozen test per task and publish only numerical evidence and rules."""

import argparse
import json
from pathlib import Path

from trinkle import run_test

from . import memory_ablation as bench


def finish(root, name, study):
    choice = study["choice"]
    path = root / choice
    selection = bench.read(path / "summary.json")
    if selection["test"] is None:
        selection = run_test(
            bench.TASKS[name], out=path, resume=(path / "test.sqlite").exists()
        )
    if bench.audit_overlap(root, name):
        raise ValueError("Reserved test overlaps selection")
    return {
        "test": name,
        "choice": choice,
        "seeds": bench.read(path / "freeze.json")["seeds"],
        "policy": bench.read(path / "best.json"),
        "sha256": selection["sha256"],
        "comparison": selection["test"],
    }


def publish(root, transfer, evidence):
    primary = bench.read(root / "report.json")
    secondary = bench.read(transfer / "report.json")
    # Verify all choices and full exclusions before the first draw.
    for name in bench.TASKS:
        study = primary[name]
        plans, excluded = bench.blocks(name)
        if set(study["blocks"]) != {
            str(s) for s, _ in plans
        } or study != bench.summarize(name, study["blocks"]):
            raise ValueError("Selection differs from the registered comparison")
        path = root / study["choice"]
        if bench.read(path / "plan.json")["test_exclude"] != list(excluded):
            raise ValueError("Missing comparison exclusions")
    audits = [finish(root, name, primary[name]) for name in bench.TASKS]
    with evidence.open("x", encoding="utf-8") as output:
        for name, result in (primary | {"transfer": secondary}).items():
            for seed, block in result["blocks"].items():
                for mode, row in block.items():
                    mask = "".join(str(int(v)) for v in row["mask"])
                    data = {
                        "study": name,
                        "block": seed,
                        "mode": mode,
                        **row,
                        "mask": mask,
                    }
                    print(
                        json.dumps(data, allow_nan=False, separators=(",", ":")),
                        file=output,
                    )
        for audit in audits:
            print(
                json.dumps(audit, allow_nan=False, separators=(",", ":")), file=output
            )
            print(audit["choice"], audit["comparison"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    publish(args.primary, args.transfer, args.out)
