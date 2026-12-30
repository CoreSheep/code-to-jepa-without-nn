"""Simulate stopped tests and verify recovery without new cases or new proposals."""

import json
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from examples.catch import coach, task
from tests import source_env
from trinkle import InvalidPolicy, optimize, records, run_test


class TestRecovery(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory())) / "run"
        optimize(
            task, coach, out=self.out, rounds=1, seed=4, test_size=3, defer_test=True
        )

    def read(self, name):
        return json.loads((self.out / name).read_bytes())

    def interrupt(self, after):
        calls = []

        def trial(act, seed):
            if len(calls) == after:
                raise KeyboardInterrupt
            calls.append(seed)
            return task.run(act, seed)

        with self.assertRaises(KeyboardInterrupt):
            run_test(replace(task, run=trial), out=self.out)
        return calls

    def test_resume_only_missing_rows_of_selected_policy(self):
        done = self.interrupt(4)
        seeds = self.read("freeze.json")["seeds"]
        self.assertEqual(done, seeds + seeds[:1])
        with self.assertRaisesRegex(ValueError, "already reserved"):
            run_test(task, out=self.out)
        calls = []

        def trial(act, seed):
            calls.append(seed)
            return task.run(act, seed)

        with patch("trinkle.loop.draw_test", side_effect=AssertionError):
            result = run_test(replace(task, run=trial), out=self.out, resume=True)
        self.assertEqual(calls, seeds[1:])
        self.assertEqual(result["test"]["selected"]["passes"], 3)
        for report in self.read("audit.json").values():
            self.assertEqual(report["seeds"], seeds)
            self.assertEqual(len(report["trials"]), 3)
        with self.assertRaisesRegex(ValueError, "already completed"):
            run_test(task, out=self.out, resume=True)

    def test_crashes_publishing_draw_and_summary_do_not_change_cases(self):
        write = records.write

        def fail_on(name):
            def write_or_fail(path, value):
                if path.name == name:
                    raise OSError("disk full")
                write(path, value)

            return patch("trinkle.records.write", side_effect=write_or_fail)

        with fail_on("freeze.json"), self.assertRaises(OSError):
            run_test(task, out=self.out)
        with patch("trinkle.loop.draw_test", side_effect=AssertionError):
            with fail_on("summary.json"), self.assertRaises(OSError):
                run_test(task, out=self.out, resume=True)
            saved = self.read("audit.json")
            job = replace(task, run=lambda *args: self.fail("unexpected simulation"))
            run_test(job, out=self.out, resume=True)
        self.assertEqual(self.read("audit.json"), saved)

    def test_completed_invalid_policy_is_not_retried(self):
        def trial(act, seed):
            if seed == self.read("freeze.json")["seeds"][0]:
                raise InvalidPolicy("invalid action")
            raise InterruptedError

        with self.assertRaises(InterruptedError):
            run_test(replace(task, run=trial), out=self.out)
        result = run_test(task, out=self.out, resume=True)
        self.assertIsNone(result["baseline_audit"]["mean"])
        row = self.read("audit.json")["baseline"]["trials"][0]
        self.assertEqual(
            row, {"passed": False, "score": None, "error": "invalid action"}
        )

    def test_resume_refuses_changes_before_scoring(self):
        self.interrupt(2)
        job = replace(task, run=lambda *args: self.fail("unexpected simulation"))
        for file in (
            "initial.json",
            "best.json",
            "plan.json",
            "freeze.json",
            "summary.json",
        ):
            with self.subTest(file=file):
                path = self.out / file
                original = path.read_bytes()
                if file == "summary.json":
                    path.write_text(json.dumps(self.read(file) | {"rounds": 2}))
                else:
                    path.write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, "changed"):
                    run_test(job, out=self.out, resume=True)
                path.write_bytes(original)
        with closing(sqlite3.connect(self.out / "test.sqlite")) as db, db:
            db.execute("DELETE FROM trials WHERE position = 1")
        with self.assertRaisesRegex(ValueError, "ledger changed"):
            run_test(job, out=self.out, resume=True)

    def test_refuse_duplicate_cases_and_unstarted_runs(self):
        with self.assertRaisesRegex(ValueError, "No interrupted"):
            run_test(task, out=self.out, resume=True)
        self.interrupt(2)
        with closing(sqlite3.connect(self.out / "test.sqlite")) as db, db:
            db.execute(
                "UPDATE trials SET entry=(SELECT entry FROM trials WHERE position=0) WHERE position=1"
            )
        with self.assertRaisesRegex(ValueError, "Unexpected test case"):
            run_test(task, out=self.out, resume=True)

    def test_lock_released_after_process_death_and_cli_resumes(self):
        script = """
import sys
from dataclasses import replace
from examples.catch import task
from trinkle import run_test

calls = 0
def wait(act, seed):
    global calls
    calls += 1
    if calls == 2:
        print("locked", flush=True)
        sys.stdin.readline()
    return task.run(act, seed)

run_test(replace(task, run=wait), out=sys.argv[1])
"""
        with subprocess.Popen(
            [sys.executable, "-S", "-c", script, str(self.out)],
            env=source_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as child:
            try:
                self.assertEqual(child.stdout.readline().strip(), "locked")
                with self.assertRaisesRegex(RuntimeError, "Another process"):
                    run_test(task, out=self.out, resume=True)
            finally:
                child.kill()
                child.wait(timeout=10)
        freeze = self.read("freeze.json")
        raw = subprocess.check_output(
            [
                sys.executable,
                "-S",
                "-m",
                "trinkle",
                "test",
                "examples.catch:task",
                "--run",
                str(self.out),
                "--resume",
            ],
            env=source_env(),
        )
        self.assertEqual(json.loads(raw)["audit"]["passes"], 3)
        self.assertEqual(self.read("freeze.json"), freeze)
