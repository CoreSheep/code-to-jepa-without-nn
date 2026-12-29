"""Evaluate frozen controllers on fresh seeds. Never select best-of-N attempts."""

import argparse
import hashlib
import importlib.util
import json
import math
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import mujoco as mj

from evidence import digest, fingerprints, source_manifest
from lab import components
from tracking import evaluate_reactive

STANDARD = 100
ROBOT_TRIALS = 12
STRESS = 32
BASELINE_SHA = "0501c5b622c5ad1ccee2f65003ac18dd158495d952c6dd623bd48c2375a7b6fc"


def seed(group, index):
    tag = f"wall-108-v1/{group}/{index}".encode()
    return (
        1_000_000
        + int.from_bytes(hashlib.sha256(tag).digest()[:4], "big") % 2_000_000_000
    )


def schedule():
    for group, n in (
        ("atari", STANDARD),
        ("sticky", STRESS),
        ("penspin", STANDARD),
        ("jepa", ROBOT_TRIALS),
        ("tracking", ROBOT_TRIALS),
        ("cube", ROBOT_TRIALS),
        ("marker", ROBOT_TRIALS),
        ("airpods", ROBOT_TRIALS),
    ):
        for i in range(n):
            yield group, seed(group, i)


def interval(k, n):
    z = 1.959964
    center = (k + z * z / 2) / (n + z * z)
    half = z * math.sqrt(k * (1 - k / n) + z * z / 4) / (n + z * z)
    return [round(100 * p, 2) for p in (center - half, center + half)]


def setup(baseline):
    global old
    if digest(Path(baseline).read_bytes()) != BASELINE_SHA:
        raise ValueError("Expected penspin.py from 9f7381a")
    spec = importlib.util.spec_from_file_location("previous_spin", baseline)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)


def spin_pair(factory, scorer, s):
    # Same position along the barrel, same physics and scoring for both versions.
    class Wide(factory):
        def reset(self, s):
            super().reset(s)
            self.offset *= 4
            self.d.joint("pen_free").qpos[0] = self.offset
            mj.mj_forward(self.m, self.d)

    with factory("penspin", s) as scene, Wide("penspin", s) as wide:
        nominal = scorer(scene, s)[0]
        stress = scorer(wide, s)[0]
    return {
        "standard": nominal["pass_trial"],
        "wide": stress["pass_trial"],
        "wide_mm": round(stress["initial_offset_mm"], 6),
    }


def run(job):
    group, s = job
    task = "atari" if group == "sticky" else group
    factory, scorer = components(task)
    if task == "penspin":
        current = spin_pair(factory, scorer, s)
        previous = spin_pair(old.Spin, old.evaluate_spin, s)
        assert current["wide_mm"] == previous["wide_mm"]
        return {
            "group": group,
            "seed": s,
            **current,
            "old_standard": previous["standard"],
            "old_wide": previous["wide"],
        }
    if task == "tracking":
        scorer = evaluate_reactive
    kwargs = {"sticky": 0.35} if group == "sticky" else {}
    with factory(task, s, **kwargs) as scene:
        row = scorer(scene, s)[0]
    result = {"group": group, "seed": s, "standard": row["pass_trial"]}
    if task == "atari":
        end = row["end"]
        result.update(
            {
                k: end[k]
                for k in (
                    "score",
                    "bricks_cleared",
                    "bricks_remaining",
                    "steps",
                    "lives",
                    "wall_restored",
                    "planned_left_right",
                )
            }
        )
    return result


def summarize(rows):
    summary = {}
    for group in dict.fromkeys(r["group"] for r in rows):
        trials = [r for r in rows if r["group"] == group]
        fields = (
            ("standard", "wide", "old_standard", "old_wide")
            if group == "penspin"
            else ("standard",)
        )
        for key in fields:
            passed = sum(r[key] for r in trials)
            n = len(trials)
            name = group if key == "standard" else f"{group}_{key}"
            summary[name] = {
                "passed": passed,
                "n": n,
                "wilson95_pct": interval(passed, n),
            }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=False)
    jobs = list(schedule())
    assert len({s for _, s in jobs}) == len(jobs)
    meta = {
        "signature": fingerprints(),
        "source": source_manifest(),
        "baseline": BASELINE_SHA,
        "versions": {k: version(k) for k in ("ale-py", "gymnasium", "mujoco", "numpy")},
        "jobs_digest": digest(json.dumps(jobs).encode()),
    }
    (args.dest / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")
    rows = []
    with (
        ProcessPoolExecutor(
            args.workers, initializer=setup, initargs=(args.baseline,)
        ) as pool,
        (args.dest / "runs.jsonl").open("w") as log,
    ):
        for i, result in enumerate(pool.map(run, jobs)):
            print(json.dumps(result), file=log, flush=True)
            rows.append(result)
            if (i + 1) % 10 == 0:
                print(i + 1, result["group"], flush=True)
    if meta["signature"] != fingerprints():
        raise ValueError("Source changed during validation")
    summary = summarize(rows)
    print(summary)
    report = dict(meta, summary=summary, runs=rows)
    (args.dest / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
