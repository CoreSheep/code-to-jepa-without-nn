"""Verify game evidence and replay both policies on every archived test start."""

import argparse
import hashlib
import json
from importlib import import_module
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from trinkle import Report, Trial, evaluate
from trinkle.games import GAMES
from trinkle.games.experiment import _digest, _plan, _policies, _rank, _read, _summaries
from trinkle.splits import AUDIT, _size

ARCHIVE_URL = (
    "https://github.com/CoreSheep/trinkle/releases/download/arcade-v1/trinkle-games.zip"
)
ARCHIVE_SHA256 = "7790d918b2204e32a30536128478a2c86e078c1a493cc6a77a2fd6826e09455a"

FROZEN = ("baseline", "best", "candidates", "plan", "train", "validation")
FILES = (*FROZEN, "freeze", "test-seeds", "test")


def _match(actual, expected, label):
    # Compare JSON types too. Python alone equates True with 1.
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(
        expected, sort_keys=True, allow_nan=False
    ):
        raise ValueError(f"{label} mismatch")


def _stage(path, name, stage, names, seeds):
    """Recount selection rows without running a new search."""
    saved = _read(path / f"{stage}.json")
    reports = {}
    for key in names:
        trials = tuple(Trial(**row) for row in saved[key]["trials"])
        if len(trials) != len(seeds):
            raise ValueError(f"{name} {stage} trial count mismatch")
        reports[key] = Report(name, seeds, trials)
    _match(saved, {k: r.data() for k, r in reports.items()}, f"{name} {stage}")
    return reports


def _game(path, name, hashes):
    game = import_module(f"trinkle.games.{name}")
    task = game.task
    frozen = _read(path / "freeze.json")
    files = {f"{k}.json": hashes[f"{name}/{k}.json"] for k in FROZEN}
    _match(frozen["files"], files, f"{name} frozen files")
    _match(frozen["game_sha256"], _digest(Path(game.__file__)), f"{name} source")

    saved = _read(path / "plan.json")
    if type(saved["seed"]) is not int:
        raise ValueError(f"{name} invalid experiment seed")
    previous = saved["previous"]
    policies = _policies(game, previous)
    candidates = list(policies)[1:]
    plan, pilot = _plan(
        task,
        saved["seed"],
        _size("training", len(saved["development"]), 1000),
        _size("validation", len(saved["validation"]), 1000),
        _size("test", saved["audit_size"], 10000),
        previous,
    )
    _match(
        saved,
        {
            "seed": saved["seed"],
            "candidate_order": candidates,
            "previous": previous,
            **plan.data(),
        },
        f"{name} plan",
    )
    seeds = _read(path / "test-seeds.json")
    if len(seeds) != plan.test_size or any(
        type(s) is not int or s not in AUDIT for s in seeds
    ):
        raise ValueError(f"{name} invalid test seeds")
    cases = (*pilot, *plan.train, *plan.validation, *seeds)
    if len(set(map(task.case_group or int, cases))) != len(cases):
        raise ValueError(f"{name} repeated case or group")

    _match(_read(path / "candidates.json"), policies, f"{name} candidates")
    train = _stage(path, name, "train", policies, plan.train)
    leaders = sorted(candidates, key=lambda k: _rank(train[k]), reverse=True)[:3]
    valid = _stage(path, name, "validation", ("baseline", *leaders), plan.validation)
    winner = max(valid, key=lambda k: _rank(valid[k]))
    _match(frozen["winner"], winner, f"{name} winner")

    test = {}
    for side, file, key in (
        ("baseline", "baseline", "baseline"),
        ("selected", "best", winner),
    ):
        rule = _read(path / f"{file}.json")
        _match(rule, policies[key], f"{name} {side} rule")
        test[side] = evaluate(task, seeds, rule)
    _match(
        _read(path / "test.json"),
        {k: r.data() for k, r in test.items()},
        f"{name} test replay",
    )
    pairs = list(zip(test["baseline"].trials, test["selected"].trials, strict=True))
    return {
        "winner": winner,
        "sha256": files["best.json"],
        "train": _summaries(train),
        "validation": _summaries(valid),
        "test": {
            **_summaries(test),
            "gained": sum(not a.passed and b.passed for a, b in pairs),
            "lost": sum(a.passed and not b.passed for a, b in pairs),
        },
    }


def verify(root):
    root = Path(root)
    hashes = {
        f"{name}/{file}.json": _digest(root / name / f"{file}.json")
        for name in GAMES
        for file in FILES
    }
    hashes["summary.json"] = _digest(root / "summary.json")
    _match(_read(root / "checksums.json"), hashes, "Checksums")
    summary = {name: _game(root / name, name, hashes) for name in GAMES}
    _match(_read(root / "summary.json"), summary, "Summary")
    return summary


def verify_published():
    """Replay the pinned arcade-v1 upgrade without touching local runs."""
    with urlopen(ARCHIVE_URL, timeout=30) as response:
        payload = response.read(1024 * 1024)
    if hashlib.sha256(payload).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Published game archive failed SHA-256 verification")
    with TemporaryDirectory() as root, ZipFile(BytesIO(payload)) as archive:
        archive.extractall(root)
        return verify(Path(root) / "upgrade")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "directory", type=Path, nargs="?", help="Extracted experiment directory"
    )
    source.add_argument(
        "--published",
        action="store_true",
        help="Download and replay the 900 published arcade cases",
    )
    args = parser.parse_args()
    try:
        games = verify_published() if args.published else verify(args.directory)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    for name, result in games.items():
        pair = result["test"]
        print(
            f"{name} replay matched. {pair['selected']['total']} paired cases, "
            f"{pair['baseline']['passes']} baseline passes, "
            f"{pair['selected']['passes']} selected passes."
        )


if __name__ == "__main__":
    main()
