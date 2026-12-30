"""Protect deferred evaluation when the environment behind a task changes."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.catch import coach, task
from trinkle import optimize, run_test


class TaskRevision(unittest.TestCase):
    def test_require_the_selected_environment_before_drawing_test_cases(self):
        out = Path(self.enterContext(TemporaryDirectory())) / "run"
        prompts = []

        def agent(prompt):
            prompts.append(prompt)
            return coach(prompt)

        original = replace(task, revision="physics-7.scorer-2")
        optimize(original, agent, out=out, rounds=1, seed=2, defer_test=True)
        self.assertNotIn(original.revision, prompts[0])
        plan = json.loads((out / "plan.json").read_bytes())
        self.assertEqual(plan["task_revision"], original.revision)

        for changed in (task, replace(original, revision="physics-7.scorer-3")):
            with self.subTest(revision=changed.revision):
                with self.assertRaisesRegex(ValueError, "revision"):
                    run_test(changed, out=out)
                self.assertFalse((out / "freeze.json").exists())
        self.assertEqual(run_test(original, out=out)["test"]["selected"]["passes"], 8)

    def test_reject_ambiguous_revision_labels(self):
        for label in ("", " ", 3, False):
            with self.subTest(label=label), self.assertRaises(ValueError):
                replace(task, revision=label)
