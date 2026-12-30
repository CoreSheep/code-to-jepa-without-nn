"""Ordered process evaluation inside serial policy selection, without providers."""

import json
import os
import subprocess
import sys
import unittest
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from examples.catch import task
from tests import source_env
from trinkle import optimize, run_test
from trinkle.splits import AUDIT

NAME = "examples.catch:task"


class ParallelSelection(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_prompts_decisions_and_ordered_failures_match(self):
        parent = os.getpid()

        def run(workers):
            prompts = []
            out = self.root / str(workers)
            answers = iter(
                [
                    # This fails on one unseen observation in each held-out split.
                    '{"target": "20 if x > 4 else x + speed * seconds"}',
                    '{"target": "1 / 0"}',
                    '{"target": "x"}',
                ]
            )

            def coach(prompt):
                self.assertEqual(os.getpid(), parent)
                prompts.append(prompt)
                return next(answers)

            with (
                patch("trinkle.loop.draw_test", return_value=list(AUDIT[:4])),
                patch(
                    "trinkle.batch.ProcessPoolExecutor", wraps=ProcessPoolExecutor
                ) as executor,
            ):
                result = optimize(
                    NAME, coach, out=out, workers=workers, seed=1, test_size=4
                )
                self.assertEqual(executor.call_count, int(workers > 1))
            self.assertEqual(result["decisions"], ["accept", "invalid", "reject"])
            self.assertEqual(len(prompts), 3)
            for name in ("validation.json", "audit.json"):
                selected = json.loads((out / name).read_bytes())["selected"]
                self.assertEqual(selected["passes"], 3)
                self.assertIsNone(selected["mean"])
                self.assertIn("outside", selected["trials"][-1]["error"])
            return prompts, {
                p.name: p.read_bytes()
                for p in out.iterdir()
                if p.name not in ("summary.json", "test.sqlite")
            }

        self.assertEqual(run(1), run(2))

    def test_incompatible_modes_create_no_artifacts_or_agent_calls(self):
        for target, options in [
            (task, {}),
            (NAME, {"python": True}),
            (NAME, {"initial": "def act(obs): return {}"}),
        ]:
            with self.subTest(options=options), self.assertRaises(TypeError):
                optimize(target, self.fail, workers=2, out=self.root / "bad", **options)
        self.assertFalse((self.root / "bad").exists())

    def test_parallel_test_refuses_python_before_reserving_cases(self):
        out = self.root / "python"
        with patch(
            "trinkle.sandbox.isolated",
            side_effect=lambda _: nullcontext(lambda obs: {"target": obs["x"]}),
        ):
            optimize(
                task,
                lambda _: task.baseline(True),
                python=True,
                rounds=1,
                defer_test=True,
                out=out,
            )
        with self.assertRaisesRegex(TypeError, "workers=1"):
            run_test(NAME, out=out, workers=2)
        self.assertFalse((out / "freeze.json").exists())

    def test_cli_deferred_parallel_test_without_dependencies(self):
        out = self.root / "deferred"

        def run(command, *args):
            result = subprocess.run(
                [
                    sys.executable,
                    "-S",
                    "-m",
                    "trinkle",
                    command,
                    NAME,
                    "--workers",
                    "2",
                    *args,
                ],
                env=source_env(),
                capture_output=True,
                check=True,
            )
            return json.loads(result.stdout)

        selection = run(
            "optimize",
            "--agent",
            "examples.catch:coach",
            "--rounds",
            "1",
            "--seed",
            "1",
            "--defer-test",
            "--out",
            out,
        )
        self.assertIsNone(selection["test"])
        self.assertFalse((out / "freeze.json").exists())
        final = run("test", "--run", out)
        self.assertEqual(final["test"]["selected"]["passes"], 8)
        self.assertEqual(final["sha256"], selection["sha256"])
