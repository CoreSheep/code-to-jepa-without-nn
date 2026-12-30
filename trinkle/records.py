"""Local experiment files and one durable, ordered ledger per frozen test."""

import hashlib
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .splits import AUDIT


def serialize(value):
    data = (
        value
        if isinstance(value, str)
        else json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n"
    )
    return data.encode("utf-8")


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(serialize(value))
    tmp.replace(path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def task_contract(task):
    """Hash the task declaration consistently across workers and deferred tests."""
    return digest(
        serialize(
            {
                "name": task.name,
                "goal": task.goal,
                "inputs": task.inputs,
                "outputs": {
                    name: asdict(value) for name, value in task.outputs.items()
                },
                "feedback": task.feedback,
                "grouped": task.case_group is not None,
            }
        )
    )


class _TestLedger:
    """One local transaction per result. Verify the entire prefix before continuing."""

    @staticmethod
    def reserve(path, anchor, summary, draw):
        frozen = serialize({"sha256": summary["sha256"], "seeds": draw})
        # Publish only a fully committed reservation, before the first simulation.
        with TemporaryDirectory(dir=path.parent) as tmp:
            staging = Path(tmp) / path.name
            with closing(sqlite3.connect(staging)) as db, db:
                db.execute("CREATE TABLE state (frozen BLOB, tip TEXT)")
                db.execute(
                    "CREATE TABLE trials (position INTEGER PRIMARY KEY, entry BLOB)"
                )
                db.execute(
                    "INSERT INTO state VALUES (?, ?)",
                    (frozen, digest(anchor + frozen)),
                )
            staging.replace(path)

    def __init__(self, db, out, anchor, size):
        self.db = db
        self.rows = {"baseline": [], "selected": []}
        ((frozen, expected),) = db.execute("SELECT frozen, tip FROM state")
        self.tip = digest(anchor + frozen)
        self.seeds = json.loads(frozen).get("seeds", [])
        if (
            len(self.seeds) != size
            or any(type(s) is not int or s not in AUDIT for s in self.seeds)
            or len(set(self.seeds)) != size
        ):
            raise ValueError("Invalid frozen test cases")
        self.count = 0
        for position, entry in db.execute(
            "SELECT position, entry FROM trials ORDER BY position"
        ):
            side, seed, row = json.loads(entry)
            index = self.count % size
            expected_side = "baseline" if self.count < size else "selected"
            if (
                position != self.count
                or side != expected_side
                or seed != self.seeds[index]
                or self.count >= 2 * size
            ):
                raise ValueError("Unexpected test case in ledger")
            self.rows[side].append(row)
            self.tip = digest(self.tip.encode() + entry)
            self.count += 1
        if self.tip != expected:
            raise ValueError("Test reservation or ledger changed")

        # The database commits first. A crash before publishing the JSON view is safe.
        path = out / "freeze.json"
        if not path.exists() and self.count == 0:
            write(path, json.loads(frozen))
        if not path.exists() or path.read_bytes() != frozen:
            raise ValueError("freeze.json changed after the test draw")

    def save(self, side, seed, row):
        entry = serialize([side, seed, row])
        self.tip = digest(self.tip.encode() + entry)
        with self.db:
            self.db.execute("INSERT INTO trials VALUES (?, ?)", (self.count, entry))
            self.db.execute("UPDATE state SET tip = ?", (self.tip,))
        self.count += 1


@contextmanager
def locked_selection(out, resume):
    """Hold the run lock through publication. Closing the descriptor releases it."""
    with (out / "selection.json").open("rb") as selection:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(selection.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(selection, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another process may be testing this run") from exc
        started = (out / "test.sqlite").exists()
        if resume and not started:
            raise ValueError("No interrupted test to resume")
        if not resume and (started or (out / "freeze.json").exists()):
            raise ValueError("This run has already reserved its test cases")
        yield json.load(selection)


@contextmanager
def test_ledger(out, hashes, summary, size, draw):
    path = out / "test.sqlite"
    anchor = serialize([hashes, summary])
    try:
        if draw is not None:
            _TestLedger.reserve(path, anchor, summary, draw)
        with closing(sqlite3.connect(path)) as db:
            yield _TestLedger(db, out, anchor, size)
    except sqlite3.Error as exc:
        raise ValueError(f"Cannot use test ledger: {exc}") from exc
