"""Offline rule search. Freeze all games before drawing any final test cases."""

import hashlib
import json
from importlib import import_module
from pathlib import Path
from random import Random

from ..batch import MAX_WORKERS, Evaluator
from ..splits import DEVELOPMENT, VALIDATION, SplitPlan, _sample, _size, draw_test
from . import GAMES

PILOT = DEVELOPMENT[:7000]


def _write(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def _read(path):
    return json.loads(path.read_bytes())


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _previous(root, name):
    """Reuse the previous winner and case IDs. Never load prior scores or test rows."""
    path = Path(root) / name
    hashes = _read(path.parent / "checksums.json")
    for filename in ("plan.json", "best.json", "test-seeds.json"):
        if hashes[f"{name}/{filename}"] != _digest(path / filename):
            raise ValueError(f"{name} previous {filename} changed")
    plan = _read(path / "plan.json")
    return {
        "policy": _read(path / "best.json"),
        "excluded": sorted(
            set(
                plan.get("previous", {}).get("excluded", [])
                + plan["development"]
                + plan["validation"]
                + _read(path / "test-seeds.json")
            )
        ),
    }


def _policies(game, previous):
    if "baseline" in game.CANDIDATES:
        raise ValueError(
            "The candidate name 'baseline' is reserved for the reference policy"
        )
    baseline = previous["policy"] if previous else game.task.baseline()
    return {
        "baseline": baseline,
        **{k: v for k, v in game.CANDIDATES.items() if v != baseline},
    }


def _plan(task, seed, train_size, validation_size, test_size, previous=None):
    # Reserve one representative per excluded group for the final draw.
    group = task.case_group or int
    blocked = previous["excluded"] if previous else ()
    pilot = {group(s): s for s in (*PILOT, 40100, *blocked)}
    seen = set(pilot)
    val = _sample(
        Random(f"val:{task.name}:{seed}"), VALIDATION, validation_size, group, seen
    )
    train = _sample(
        Random(f"train:{task.name}:{seed}"),
        DEVELOPMENT[len(PILOT) :],
        train_size,
        group,
        seen,
    )
    plan = SplitPlan(tuple(train), (), tuple(val), test_size)
    return plan, tuple(pilot.values())


def _rank(report):
    return report.passes, report.mean


def _stage(path, runner, cases, policies):
    reports = {key: runner.evaluate(cases, rule) for key, rule in policies.items()}
    _write(path, {key: report.data() for key, report in reports.items()})
    return reports


def _summaries(reports):
    return {key: report.summary() for key, report in reports.items()}


def _select(game, path, workers, seed, sizes, previous):
    path.mkdir()
    plan, pilot = _plan(game.task, seed, *sizes, previous)
    policies = _policies(game, previous)
    candidates = list(policies)[1:]
    _write(
        path / "plan.json",
        {
            "seed": seed,
            "candidate_order": candidates,
            "previous": previous or {},
            **plan.data(),
        },
    )
    _write(path / "candidates.json", policies)
    with Evaluator(f"{game.__name__}:task", workers) as runner:
        train = _stage(path / "train.json", runner, plan.train, policies)
        leaders = sorted(candidates, key=lambda k: _rank(train[k]), reverse=True)[:3]
        finalists = {k: policies[k] for k in ("baseline", *leaders)}
        valid = _stage(path / "validation.json", runner, plan.validation, finalists)
    winner = max(valid, key=lambda k: _rank(valid[k]))
    _write(path / "baseline.json", policies["baseline"])
    _write(path / "best.json", finalists[winner])
    locked = {p.name: _digest(p) for p in path.glob("*.json")}
    _write(
        path / "freeze.json",
        {
            "winner": winner,
            "files": locked,
            "game_sha256": _digest(Path(game.__file__)),
        },
    )
    return {
        "winner": winner,
        "sha256": locked["best.json"],
        "train": _summaries(train),
        "validation": _summaries(valid),
    }, pilot


def _check(game, path):
    frozen = _read(path / "freeze.json")
    if _digest(Path(game.__file__)) != frozen["game_sha256"]:
        raise ValueError(f"{game.task.name} simulator changed")
    for filename, digest in frozen["files"].items():
        if _digest(path / filename) != digest:
            raise ValueError(f"{filename} changed after selection")


def _test(game, path, workers, reserved):
    _check(game, path)
    if _digest(path / "test-seeds.json") != reserved:
        raise ValueError(f"{game.task.name} test seeds changed after reservation")
    seeds = _read(path / "test-seeds.json")
    pair = {
        "baseline": _read(path / "baseline.json"),
        "selected": _read(path / "best.json"),
    }
    with Evaluator(f"{game.__name__}:task", workers) as runner:
        reports = _stage(path / "test.json", runner, seeds, pair)
    before, after = (reports[k].trials for k in pair)
    pairs = list(zip(before, after, strict=True))
    return {
        **_summaries(reports),
        "gained": sum(not a.passed and b.passed for a, b in pairs),
        "lost": sum(a.passed and not b.passed for a, b in pairs),
    }


def run(
    out,
    *,
    previous=None,
    workers=1,
    seed=20261230,
    train_size=64,
    validation_size=32,
    test_size=100,
):
    """Run a new experiment. Only training and validation use the supplied seed."""
    _size("workers", workers, MAX_WORKERS)
    _size("train_size", train_size, 1000)
    _size("validation_size", validation_size, 1000)
    _size("test_size", test_size, 10000)
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    games = {name: import_module(f".{name}", __package__) for name in GAMES}
    summary, pilot = {}, {}
    for name, game in games.items():
        summary[name], pilot[name] = _select(
            game,
            root / name,
            workers,
            seed,
            (train_size, validation_size, test_size),
            _previous(previous, name) if previous is not None else None,
        )
    reservations = {}
    for name, game in games.items():
        path = root / name
        _check(game, path)
        plan = _read(path / "plan.json")
        plan["development"].extend(pilot[name])
        seeds = draw_test(plan, game.task.case_group or int)
        _write(path / "test-seeds.json", seeds)
        reservations[name] = _digest(path / "test-seeds.json")
    for name, game in games.items():
        summary[name]["test"] = _test(game, root / name, workers, reservations[name])
    _write(root / "summary.json", summary)
    _write(
        root / "checksums.json",
        {
            path.relative_to(root).as_posix(): _digest(path)
            for path in root.rglob("*.json")
        },
    )
    return summary
