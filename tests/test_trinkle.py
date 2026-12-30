"""Public behavior of the feedback loop, with no simulator or provider dependency."""

import unittest

from trinkle import Output, Task, Trial, evaluate


def intercept(act, case):
    error = act(x=case)["target"] - case
    return Trial(abs(error) < 0.1, -abs(error), {"error": error})


catch = Task("catch", "Reach x", ("x",), {"target": Output("0", -100, 100)}, intercept)


class Evaluation(unittest.TestCase):
    def test_custom_simulator_and_cases(self):
        report = evaluate(catch, [-3, 0, 4])
        self.assertEqual(report.passes, 1)
        self.assertAlmostEqual(report.mean, -7 / 3)
        self.assertEqual(report.trials[0].metrics["error"], 3)
        self.assertEqual(evaluate(catch, [-3, 0, 4], {"target": "x"}).passes, 3)

    def test_illegal_edit_cannot_reach_the_simulator(self):
        from trinkle import InvalidPolicy

        for expression in (
            "x if 1 else open('anything')",
            "seed",
            "1/0",
            "1e300",
            "101",
        ):
            with self.subTest(expression=expression), self.assertRaises(InvalidPolicy):
                evaluate(catch, [1], {"target": expression})

    def test_python_is_separate_and_rejects_non_policy_code(self):
        from trinkle import InvalidPolicy

        for source in ("import os\ndef act(obs): return {}", "import torch", "x = 1"):
            with self.assertRaises(InvalidPolicy):
                evaluate(catch, [3], source)


class Optimization(unittest.TestCase):
    def test_promote_on_paired_trials_then_freeze_before_audit(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from trinkle import optimize

        task = Task(
            "servo",
            "Follow x",
            ("x",),
            catch.outputs,
            lambda act, seed: intercept(act, 1 + seed % 10),
        )
        prompts = []
        answers = iter(['{"target":"x"}', '{"target":"x + 1"}', '{"target":"seed"}'])

        def agent(prompt):
            prompts.append(prompt)
            return next(answers)

        with TemporaryDirectory() as d:
            run = Path(d) / "run"
            result = optimize(task, agent, out=run, rounds=3, trials=3, audit=5)
            self.assertEqual(result["audit"]["passes"], 5)
            self.assertEqual(
                json.loads((run / "best.json").read_text()), {"target": "x"}
            )
            self.assertEqual(result["accepted"], 1)
            history = [
                json.loads(row)
                for row in (run / "events.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                [r["decision"] for r in history], ["accept", "reject", "invalid"]
            )
            self.assertIn("feedback", prompts[1])
            for prompt in prompts:
                self.assertNotIn('"seeds"', prompt)
            with self.assertRaises(FileExistsError):
                optimize(task, agent, out=run, rounds=1)


class Commands(unittest.TestCase):
    def test_end_to_end_from_cli(self):
        import json
        import subprocess
        import sys
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as d:
            base = [sys.executable, "-m", "trinkle"]
            target = "examples.catch:task"
            proc = subprocess.run(
                [
                    *base,
                    "optimize",
                    target,
                    "--agent",
                    "examples.catch:coach",
                    "--rounds",
                    "2",
                    "--trials",
                    "4",
                    "--out",
                    d + "/run",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            best = json.loads(proc.stdout)["policy"]
            report = json.loads(
                subprocess.check_output(
                    [*base, "eval", target, "--policy", best, "--seeds", "9,15,41"]
                )
            )
            self.assertEqual(report["passes"], 3)


class Selection(unittest.TestCase):
    def test_development_only_gain_is_rejected_and_fresh_audit_never_reaches_agent(
        self,
    ):
        import hashlib
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from trinkle import optimize
        from trinkle.loop import AUDIT, CONFIRMATION, DEVELOPMENT

        prompts = []
        calls = []

        def trial(act, seed):
            calls.append(seed)
            truth = 1 if seed in DEVELOPMENT else 0
            error = abs(act(x=1)["target"] - truth)
            return Trial(error == 0, -error, {"internal_id": seed, "distance": error})

        def agent(prompt):
            prompts.append(prompt)
            return '{"target":"x"}'

        job = Task(
            "servo", "Track", ("x",), catch.outputs, trial, feedback=("distance",)
        )
        with TemporaryDirectory() as d:
            root = Path(d) / "run"
            result = optimize(
                job, agent, out=root, rounds=2, seed=613, trials=3, audit=4
            )
            self.assertEqual(result["accepted"], 0)
            self.assertEqual(result["audit"]["passes"], 4)
            self.assertEqual(len(prompts), 2)
            self.assertNotIn("internal_id", "".join(prompts))
            self.assertIn("distance", prompts[0])
            self.assertEqual(sum(s in CONFIRMATION for s in calls), 12)
            self.assertEqual(len({s for s in calls if s in CONFIRMATION}), 6)
            freeze = json.loads((root / "freeze.json").read_text())
            self.assertEqual([s for s in calls if s in AUDIT], freeze["seeds"])
            self.assertEqual(
                freeze["sha256"],
                hashlib.sha256((root / "best.json").read_bytes()).hexdigest(),
            )
            self.assertEqual(
                (root / "initial.json").read_bytes(), (root / "best.json").read_bytes()
            )

    def test_a_passing_case_cannot_be_traded_for_a_higher_mean(self):
        from trinkle import Report
        from trinkle.loop import beats

        baseline = Report("catch", (1, 2), (Trial(True, 0), Trial(False, 0)))
        trade = Report("catch", (1, 2), (Trial(False, 10), Trial(True, 10)))
        self.assertFalse(beats(trade, baseline))

    def test_malformed_rule_or_unexpected_output_fails_closed(self):
        from trinkle import InvalidPolicy

        for rules in (
            {"other": "1"},
            {"target": "float('nan')"},
            {"target": "1e90 * 1e90 * 1e90 * 1e90 > 1"},
        ):
            with self.assertRaises(InvalidPolicy):
                evaluate(catch, [1], rules)

    def test_reject_duplicate_cases_and_invalid_result(self):
        with self.assertRaises(ValueError):
            evaluate(catch, [3, 3])
        with self.assertRaises(ValueError):
            Trial(True, float("nan"))
        job = Task("bad", "Test", ("x",), catch.outputs, lambda act, s: 7)
        with self.assertRaises(TypeError):
            evaluate(job, [1])


class Audit(unittest.TestCase):
    def test_unseen_invalid_action_counts_as_failure_without_reopening_selection(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from trinkle import optimize
        from trinkle.loop import AUDIT

        calls = []

        def episode(act, case):
            calls.append(case)
            x = 0 if case in AUDIT else 1
            error = abs(act(x=x)["target"] - 1)
            return Trial(error == 0, -error)

        job = Task("servo", "Aim at 1", ("x",), catch.outputs, episode)

        def agent(prompt):
            self.assertFalse(any(s in AUDIT for s in calls))
            return '{"target":"1/x"}'

        with TemporaryDirectory() as d:
            root = Path(d) / "audit"
            result = optimize(job, agent, out=root, rounds=1, trials=2, audit=3)
            self.assertEqual(result["accepted"], 1)
            self.assertEqual(result["audit"], {"passes": 0, "total": 3, "mean": None})
            selected = json.loads((root / "audit.json").read_text())["selected"]
            self.assertEqual(len(selected["trials"]), 3)
            self.assertTrue(all("error" in row for row in selected["trials"]))
            self.assertEqual(len({s for s in calls if s in AUDIT}), 3)
