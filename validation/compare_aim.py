"""Paired ablation. Keep prediction and paddle braking, disable only shot steering."""

import json
from concurrent.futures import ProcessPoolExecutor
from statistics import median
from unittest.mock import patch

from .evidence import REPORT, matches_report
from .validate import run


def centered(seed):
    with patch("trinkle.tasks.gym.brick_policy.plan", new=lambda *args: 0):
        result = run(("atari", seed))
    return {k: result[k] for k in ("seed", "standard", "bricks_cleared", "steps")}


def summary(rows):
    cleared = [r for r in rows if r["standard"]]
    return {
        "clears": len(cleared),
        "median_frames_if_cleared": median(r["steps"] for r in cleared)
        if cleared
        else None,
    }


def compare(active, baseline):
    paired = []
    for a, b in zip(active, baseline, strict=True):
        if a["seed"] != b["seed"]:
            raise ValueError("Mismatched episodes")
        if a["standard"] and b["standard"]:
            paired.append((a["steps"], b["steps"]))
    return {
        "active": summary(active),
        "center": summary(baseline),
        "both_cleared": {
            "episodes": len(paired),
            "active_faster": sum(a < b for a, b in paired),
            "active_median_frames": median(a for a, _ in paired) if paired else None,
            "center_median_frames": median(b for _, b in paired) if paired else None,
        },
        "center_runs": baseline,
    }


if __name__ == "__main__":
    report = json.loads(REPORT.read_text())
    if not matches_report(report):
        raise ValueError("Validate this revision first")
    active = [r for r in report["runs"] if r["group"] == "atari"]
    with ProcessPoolExecutor(5) as pool:
        baseline = list(pool.map(centered, [r["seed"] for r in active]))
    print(json.dumps(compare(active, baseline), indent=2))
