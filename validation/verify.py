"""Recount the published trials using the Python standard library only."""

import argparse
import csv
import hashlib
import json
from itertools import zip_longest
from pathlib import Path
from statistics import mean, median

from ._pins import HOLDOUT_SHA
from .evidence import DATA, PLAN_SHA, fingerprints, published

DIMS = {
    "jepa": 8,
    "tracking": 2,
    "cube": 2,
    "marker": 4,
    "airpods": 2,
    "penspin": 1,
    "atari": 1,
}


def load(name):
    return json.loads((DATA / name).read_text())


def check_draw(plan, rows, previous):
    seeds = plan["seeds"]
    if len(seeds) != 1000 or len(set(seeds)) != len(seeds):
        raise ValueError("Missing or repeated seeds")
    if min(seeds) < 2_050_000_000 or max(seeds) >= 2_147_483_647:
        raise ValueError("Seed outside the reserved range")
    if set(seeds).intersection(r["seed"] for r in previous["runs"]):
        raise ValueError("Seed reused from the video benchmark")
    if [r["seed"] for r in rows] != seeds:
        raise ValueError("Missing, reordered or replaced trials")
    if plan != load("plan.json"):
        raise ValueError("Expected the published plan")
    expected = {k: v for k, v in published().items() if not k.startswith("sim/")}
    if fingerprints(external=False) != expected:
        raise ValueError("Local replay sources differ from the verified layout")


def recount(rows):
    results = {}
    for task, dim in DIMS.items():
        for group in ("standard", "shifted"):
            batch = [r for r in rows if (r["task"], r["group"]) == (task, group)]
            expected = 100 if group == "standard" or dim == 1 else 20
            if len(batch) != expected or any(
                type(r["passed"]) is not bool or len(r["start"]) != dim for r in batch
            ):
                raise ValueError(f"Invalid trials for {task} {group}")
            starts = {tuple(r["start"]) for r in batch}
            if task == "atari":
                if group == "shifted" and len(starts) < 2:
                    raise ValueError("The paddle never moved")
                for r in batch:
                    if (group == "standard") != (r["pre_serve_frames"] == 0):
                        raise ValueError("Unexpected serve setup")
                    if r["frames"] > 54_000 or r["passed"] != (
                        r["bricks"] == 108 and r["score"] == 432
                    ):
                        raise ValueError("Invalid wall result")
            else:
                inner, outer = (1, 4) if task == "penspin" else (12, 20)
                lo, hi = (0, inner) if group == "standard" else (inner, outer)
                if len(starts) != expected or not all(
                    lo < max(map(abs, s)) <= hi for s in starts
                ):
                    raise ValueError(f"Repeated or out-of-range start in {task}")
            results[task, group] = (sum(r["passed"] for r in batch), len(batch))
    return results


def check_fresh(plan, rows, archived):
    """Match the original task schedule without reusing the archived test."""
    if plan["signature"] != published():
        raise ValueError("Fresh draw uses a different simulator or controller")
    seeds = plan["seeds"]
    if (
        len(seeds) != len(archived)
        or len(set(seeds)) != len(archived)
        or any(
            type(s) is not int or not 2_050_000_000 <= s < 2_147_483_647 for s in seeds
        )
    ):
        raise ValueError("Expected distinct seeds in the reserved holdout range")
    if set(seeds).intersection(r["seed"] for r in archived):
        raise ValueError("Seed reused from the published test")
    if [(r["task"], r["group"], r["seed"]) for r in rows] != [
        (r["task"], r["group"], s) for r, s in zip(archived, seeds, strict=True)
    ]:
        raise ValueError("Fresh log does not match the planned schedule")
    prior = {(r["task"], tuple(r["start"])) for r in archived}
    if any(
        r["task"] != "atari" and (r["task"], tuple(r["start"])) in prior for r in rows
    ):
        raise ValueError("Robot start reused from the published test")
    return recount(rows)


def compare_replay(original: bytes, replay: bytes):
    """Compare every logged field, including failed trials and their order."""
    pairs = zip_longest(
        original.splitlines(keepends=True), replay.splitlines(keepends=True)
    )
    for index, (expected, actual) in enumerate(pairs, 1):
        if actual != expected:
            raise ValueError(f"Replay differs from the published log at trial {index}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        type=Path,
        help="Compare a new run of the published plan byte for byte",
    )
    parser.add_argument(
        "--fresh",
        type=Path,
        nargs=2,
        metavar=("PLAN", "LOG"),
        help="Verify and recount a separate seven-task draw with new seeds",
    )
    args = parser.parse_args()
    if hashlib.sha256((DATA / "plan.json").read_bytes()).hexdigest() != PLAN_SHA:
        raise ValueError("The published test plan changed")
    raw = (DATA / "holdout.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != HOLDOUT_SHA:
        raise ValueError("Published trial log changed")
    rows = [json.loads(s) for s in raw.splitlines()]
    check_draw(load("plan.json"), rows, load("results.json"))
    if args.replay:
        compare_replay(raw, args.replay.read_bytes())
        print(f"Replay matches all {len(rows):,} published trials byte for byte.")
    for (task, group), (passed, n) in recount(rows).items():
        print(f"{task:10} {group:8} {passed:3}/{n}")
    if args.fresh:
        plan, log = args.fresh
        fresh = [json.loads(row) for row in log.read_bytes().splitlines()]
        counts = check_fresh(json.loads(plan.read_bytes()), fresh, rows)
        print(
            f"Fresh test on disjoint seeds: {sum(r['passed'] for r in fresh)}/{len(fresh)}"
        )
        for (task, group), (passed, n) in counts.items():
            print(f"{task:10} {group:8} {passed:3}/{n}")
    timing = load("timing.json")
    for name in ("pen", "atari", "suite"):
        times = timing[name]
        if len(times["seconds"]) != 5 or median(times["seconds"]) != times["median_s"]:
            raise ValueError(f"Invalid timings for {name}")
        print(f"{name:10} median {times['median_s']:.3f} s")
    with (DATA / "mujoco.csv").open() as f:
        scores = list(csv.DictReader(f))
    if [int(r["seed"]) for r in scores] != list(range(60_040_000, 60_040_256)):
        raise ValueError("Unexpected MuJoCo starts")
    for name in ("InvertedPendulum-v5", "Reacher-v5"):
        print(f"{name} mean {mean(float(r[name]) for r in scores):.3f}")


if __name__ == "__main__":
    main()
