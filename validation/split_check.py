"""Exercise selection and deferred testing on the seven simulators, offline."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from trinkle import optimize, run_test
from trinkle.tasks import GROUPS, load


def select(job):
    name, seed, root = job
    # Fixed probes check the gates. They make no claim of learning a better policy.
    edit = {
        "penspin": {"rate": "13.995"},
        "atari": {"offset": "0"},
    }.get(name, {"u0": "u0 + 0.0001"})
    out = root / name
    result = optimize(
        load(name),
        lambda _: json.dumps(edit),
        rounds=1,
        seed=seed,
        train_size=5,
        validation_size=4,
        test_size=10,
        defer_test=True,
        out=out,
    )
    if result["decisions"] == ["invalid"] or (out / "freeze.json").exists():
        raise ValueError(f"{name} did not complete selection correctly")
    return name, out


def test_selected(job):
    name, out = job
    result = run_test(load(name), out=out)
    plan = json.loads((out / "plan.json").read_bytes())
    seeds = json.loads((out / "freeze.json").read_bytes())["seeds"]
    used = plan["development"] + plan["confirmation"] + plan["validation"] + seeds
    if len(set(used)) != 23:
        raise ValueError(f"Overlapping or missing cases in {name}")
    return name, {k: result[k] for k in ("decisions", "train", "validation", "test")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = [(name, 1500 + i, args.out) for i, name in enumerate(GROUPS["all"])]
    with ProcessPoolExecutor(args.workers) as pool:
        # Finish every selection before opening the first test.
        frozen = list(pool.map(select, jobs))
        comparison = dict(pool.map(test_selected, frozen))
    (args.out / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    for name, result in comparison.items():
        print(name, result["decisions"][0], result["test"])


if __name__ == "__main__":
    main()
