"""Train, validation and test boundaries for policy search, without provider calls."""

import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from examples.catch import coach, task
from tests import source_env
from trinkle import Trial, optimize, run_test
from trinkle.__main__ import parser
from trinkle.splits import AUDIT, CONFIRMATION, DEVELOPMENT, VALIDATION


def read(directory, name):
    return json.loads((directory / f"{name}.json").read_text())


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_paired_validation_batches_and_final_test_are_separate(self):
        calls = []
        prompts = []

        def trial(act, seed):
            calls.append(seed)
            marker = "training" if seed in DEVELOPMENT else "private"
            score = act(x=0, speed=0, seconds=0)["target"]
            return Trial(score > 0, score, {"source": marker})

        def agent(prompt):
            prompts.append(prompt)
            return json.dumps({"target": str(len(prompts))})

        job = replace(task, run=trial, feedback=("source",))
        out = self.root / "experiment"
        result = optimize(
            job,
            agent,
            out=out,
            seed=3,
            rounds=2,
            train_size=3,
            validation_size=5,
            test_size=7,
            defer_test=True,
        )
        self.assertEqual(result["decisions"], ["accept", "accept"])
        plan = read(out, "plan")
        train, checks, validation = (
            plan[k] for k in ("development", "confirmation", "validation")
        )
        self.assertEqual([len(train), len(checks), len(validation)], [3, 10, 5])
        self.assertEqual(
            calls,
            train + train + checks[:5] * 2 + train + checks[5:] * 2 + validation * 2,
        )
        self.assertIsNone(result["test"])
        self.assertNotIn("audit", result)
        self.assertFalse((out / "freeze.json").exists())
        self.assertFalse((out / "audit.json").exists())
        result = run_test(job, out=out)
        test = read(out, "freeze")["seeds"]
        self.assertEqual(len(test), 7)
        self.assertEqual(calls[-14:], test * 2)
        self.assertEqual(len(set(calls)), 3 + 10 + 5 + 7)
        for cases, pool in (
            (train, DEVELOPMENT),
            (checks, CONFIRMATION),
            (validation, VALIDATION),
            (test, AUDIT),
        ):
            self.assertTrue(all(case in pool for case in cases))
        self.assertEqual(len(prompts), 2)
        for prompt in prompts:
            self.assertIn("training", prompt)
            self.assertNotIn("private", prompt)
            self.assertNotIn('"seeds"', prompt)
        for key, n in (("train", 3), ("validation", 5), ("test", 7)):
            self.assertEqual(result[key]["gained"], n)
            self.assertEqual(result[key]["lost"], 0)
            self.assertEqual(result[key]["selected"]["total"], n)
        self.assertEqual(result["test"]["selected"], result["audit"])
        self.assertEqual(result["test"]["baseline"], result["baseline_audit"])
        self.assertEqual(result, read(out, "summary"))
        with self.assertRaisesRegex(ValueError, "already"):
            run_test(job, out=out)
        self.assertEqual(len([s for s in calls if s in AUDIT]), 14)

    def test_common_validation_for_tuning_without_opening_test(self):
        def draw(name, rounds, train_size):
            out = self.root / name
            optimize(
                task,
                coach,
                out=out,
                seed=11,
                rounds=rounds,
                train_size=train_size,
                validation_size=7,
                defer_test=True,
            )
            return read(out, "plan")

        with patch("trinkle.splits.random.SystemRandom", side_effect=AssertionError):
            a = draw("a", 1, 4)
            self.assertEqual(a, draw("b", 1, 4))
            self.assertEqual(a["validation"], draw("c", 3, 8)["validation"])

    def test_policies_plan_and_task_are_checked_before_consuming_test(self):
        out = self.root / "deferred"
        optimize(task, coach, out=out, rounds=1, seed=15, defer_test=True)
        with self.assertRaisesRegex(ValueError, "task"):
            run_test(replace(task, name="different"), out=out)
        for name in ("best.json", "initial.json", "plan.json"):
            path = out / name
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "changed"):
                run_test(task, out=out)
            self.assertFalse((out / "freeze.json").exists())
            path.write_bytes(original)
        self.assertEqual(run_test(task, out=out)["audit"]["total"], 8)

    def test_bad_sizes_fail_before_any_trial(self):
        for kwargs in (
            {"train_size": 0},
            {"validation_size": False},
            {"test_size": 10001},
            {"rounds": 2.5},
            {"train_size": 2, "trials": 2},
            {"test_size": 5, "audit": 5},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                optimize(task, coach, out=self.root / "bad", **kwargs)
        self.assertFalse((self.root / "bad").exists())

    def test_same_scenario_cannot_appear_under_another_id(self):
        grouped = replace(task, case_group=lambda seed: seed % 50)
        out = self.root / "grouped"
        optimize(grouped, coach, out=out, seed=45, rounds=3, trials=5, audit=10)
        plan = read(out, "plan")
        ids = (
            plan["development"]
            + plan["confirmation"]
            + plan["validation"]
            + read(out, "freeze")["seeds"]
        )
        self.assertEqual(len({grouped.case_group(s) for s in ids}), 35)
        with self.assertRaisesRegex(ValueError, "distinct"):
            optimize(
                replace(task, case_group=lambda seed: 1),
                self.fail,
                out=self.root / "impossible",
                seed=1,
            )

    def test_independent_test_can_reveal_losses_without_reselecting(self):
        def trial(act, seed):
            want = int(seed not in AUDIT and seed not in VALIDATION)
            got = act(x=0, speed=0, seconds=0)["target"]
            return Trial(got == want, -abs(got - want))

        out = self.root / "losses"
        result = optimize(
            replace(task, run=trial),
            lambda _: '{"target":"1"}',
            out=out,
            rounds=1,
            trials=2,
            audit=3,
        )
        self.assertEqual(result["accepted"], 1)
        self.assertEqual(result["validation"]["lost"], 2)
        self.assertEqual(result["test"]["lost"], 3)
        self.assertEqual(read(out, "best")["target"], "1")

    def test_cli_rejects_conflicting_test_sizes_in_both_orders(self):
        cli = parser()
        base = ["optimize", "examples.catch:task", "--agent", "examples.catch:coach"]
        for first, last in (("--audit", "--test-size"), ("--test-size", "--audit")):
            with self.subTest(first=first):
                args = cli.parse_args([*base, first, "1000"])
                self.assertEqual(args.test_size, 1000)
                with (
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as exc,
                ):
                    cli.parse_args([*base, first, "1000", last, "1"])
                self.assertEqual(exc.exception.code, 2)

    def test_deferred_cli_with_no_dependencies(self):
        out = self.root / "cli"
        base = [sys.executable, "-S", "-m", "trinkle"]
        run = subprocess.check_output(
            [
                *base,
                "optimize",
                "examples.catch:task",
                "--agent",
                "examples.catch:coach",
                "--seed",
                "15",
                "--rounds",
                "1",
                "--train-size",
                "6",
                "--validation-size",
                "3",
                "--test-size",
                "9",
                "--defer-test",
                "--out",
                str(out),
            ],
            env=source_env(),
        )
        self.assertIsNone(json.loads(run)["test"])
        score = subprocess.check_output(
            [*base, "test", "examples.catch:task", "--run", str(out)], env=source_env()
        )
        result = json.loads(score)
        self.assertEqual(result["test"]["selected"]["passes"], 9)
        self.assertEqual(result["train"]["selected"]["total"], 6)
        self.assertEqual(result["validation"]["selected"]["total"], 3)
