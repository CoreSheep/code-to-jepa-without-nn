"""Run the same policies through independently developed framework extensions."""

import json
import unittest
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from examples import level_design
from trinkle import optimize, run_test
from trinkle.batch import evaluate_batch


class FrameworkIntegration(unittest.TestCase):
    def test_parallel_replay_matches_both_sides_of_frozen_level_test(self):
        run = Path(self.enterContext(TemporaryDirectory())) / "levels"
        optimize(
            level_design.task,
            level_design.coach,
            out=run,
            rounds=2,
            seed=19,
            train_size=16,
            validation_size=16,
            test_size=32,
            defer_test=True,
        )
        result = run_test(level_design.task, out=run)
        evidence = json.loads((run / "audit.json").read_bytes())
        seeds = json.loads((run / "freeze.json").read_bytes())["seeds"]
        for file, label in (("initial.json", "baseline"), ("best.json", "selected")):
            policy = json.loads((run / file).read_bytes())
            with self.subTest(policy=label):
                report = evaluate_batch(
                    "examples.level_design:task", seeds, policy, workers=2
                )
                self.assertEqual(list(report.seeds), evidence[label]["seeds"])
                self.assertEqual(
                    [asdict(t) for t in report.trials], evidence[label]["trials"]
                )
                self.assertEqual(report.summary(), result["test"][label])
        with self.assertRaisesRegex(ValueError, "already reserved"):
            run_test(level_design.task, out=run)

    @unittest.skipUnless(find_spec("gymnasium"), "requires Gymnasium")
    def test_gym_rollouts_preserve_order_and_failures_across_processes(self):
        task = "examples.cartpole:task"
        seeds = (100114, 100107, 100130, 100101)
        for policy, passes in ((None, 4), ({"force": "-1"}, 0)):
            with self.subTest(policy=policy):
                serial = evaluate_batch(task, seeds, policy)
                self.assertEqual(serial.passes, passes)
                self.assertEqual(evaluate_batch(task, seeds, policy, workers=2), serial)
