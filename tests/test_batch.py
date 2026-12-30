"""Public batch and CLI behavior without simulator dependencies."""

import json
import os
import subprocess
import sys
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests import source_env
from trinkle import InvalidPolicy, evaluate
from trinkle.batch import Evaluator, evaluate_batch
from trinkle.tasks import load

TASK = "examples.catch:task"
SEEDS = (110, 8, 92, 0, 7, 4, 800, 81, 5, 6, 9)


class BatchTests(unittest.TestCase):
    def test_order_and_results_match_serial_for_uneven_batches(self):
        for policy in (None, {"target": "x + speed * seconds"}):
            with self.subTest(policy=policy):
                serial = evaluate(load(TASK), SEEDS, policy)
                self.assertEqual(evaluate_batch(TASK, SEEDS, policy), serial)
                parallel = evaluate_batch(TASK, iter(SEEDS), policy, workers=2)
                self.assertEqual(parallel, serial)

    @unittest.skipUnless(find_spec("mujoco"), "requires MuJoCo")
    def test_penspin_matches_serial_simulation(self):
        cases = (101001, 101000)
        serial = evaluate(load("penspin"), cases)
        self.assertEqual(evaluate_batch("penspin", cases, workers=2), serial)

    def test_worker_loads_a_closure_and_propagates_simulation_errors(self):
        source = """
import os
from trinkle import Output, Task, Trial

def make():
    pid = os.getpid()
    def episode(act, seed):
        if seed == -1:
            raise RuntimeError("simulation interrupted")
        return Trial(True, seed, {"pid": pid, "key": "OPENAI_API_KEY" in os.environ})
    return Task("local", "Test", (), {"x": Output("0", 0, 1)}, episode)

task = make()
"""
        with TemporaryDirectory() as directory:
            Path(directory, "closure_task.py").write_text(source)
            with (
                patch.object(sys, "path", [directory, *sys.path]),
                patch.dict(os.environ, OPENAI_API_KEY="test-value"),
            ):
                target = "closure_task:task"
                report = evaluate_batch(target, [3, 5], workers=4)
                self.assertEqual([r.score for r in report.trials], [3, 5])
                for trial in report.trials:
                    self.assertNotEqual(trial.metrics["pid"], os.getpid())
                    self.assertFalse(trial.metrics["key"])
                self.assertEqual(os.environ["OPENAI_API_KEY"], "test-value")
                with self.assertRaisesRegex(RuntimeError, "simulation interrupted"):
                    evaluate_batch(target, [4, -1, 7], workers=2)

    def test_workers_reject_a_different_revision_or_task_declaration(self):
        # A long-lived notebook can retain an older import than its spawned workers.
        original = load(TASK)
        for change in ({"revision": "old-physics"}, {"goal": "old scoring rule"}):
            with (
                self.subTest(change=change),
                patch("examples.catch.task", replace(original, **change)),
                Evaluator(TASK, workers=2) as runner,
            ):
                with self.assertRaisesRegex(ValueError, "Worker task"):
                    runner.evaluate([3, 5], None)
                with self.assertRaisesRegex(ValueError, "Worker task"):
                    list(runner.rows([3, 5], None))

    def test_bad_rules_and_missing_tasks_propagate(self):
        with self.assertRaises(InvalidPolicy):
            evaluate_batch(TASK, SEEDS, {"target": "1 / 0"}, workers=2)
        with self.assertRaisesRegex(ValueError, "Unknown task"):
            evaluate_batch("unknown", [1, 2], workers=2)

    def test_invalid_requests_fail_before_scheduling(self):
        for workers in (0, -1, 33, True, 2.5):
            with self.subTest(workers=workers), self.assertRaises(ValueError):
                evaluate_batch(TASK, SEEDS, workers=workers)
        for seeds in ((), (3, 3), (False,), (7.5,)):
            with (
                self.subTest(seeds=seeds),
                self.assertRaisesRegex(ValueError, "case IDs"),
            ):
                evaluate_batch(TASK, seeds, workers=2)
        with self.assertRaisesRegex(TypeError, "workers=1"):
            evaluate_batch(TASK, SEEDS, "def act(obs): return {}", workers=2)

        with self.assertRaisesRegex(TypeError, "rule strings"):
            evaluate_batch(TASK, SEEDS, {"target": lambda x: x}, workers=2)
        with self.assertRaisesRegex(TypeError, "module:task"):
            evaluate_batch(load(TASK), SEEDS, workers=2)

    def test_cli_default_parallel_and_failed_output(self):
        cli = [sys.executable, "-S", "-m", "trinkle"]
        args = [*cli, "eval", TASK, "--seeds", "9,3,7"]
        serial = subprocess.check_output(args, env=source_env())
        parallel = subprocess.check_output([*args, "--workers", "2"], env=source_env())
        self.assertEqual(json.loads(parallel)["seeds"], [9, 3, 7])
        self.assertEqual(parallel, serial)
        with TemporaryDirectory() as directory:
            output = Path(directory, "report.json")
            policy = Path(directory, "bad.json")
            policy.write_text('{"target":"seed"}')
            failed = subprocess.run(
                [*args, "--workers", "2", "--out", output, "--policy", policy],
                env=source_env(),
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn(b"Unknown input", failed.stderr)
            self.assertFalse(output.exists())
        wrong = subprocess.run(
            [*cli, "init", TASK, "--workers", "2"],
            env=source_env(),
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(wrong.returncode, 0)
