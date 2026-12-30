"""Public catalog contract. Metadata must work without simulation dependencies."""

import json
import subprocess
import sys
import unittest
from tempfile import TemporaryDirectory

from tests import source_env


class Catalog(unittest.TestCase):
    def test_featured_order_and_groups(self):
        from trinkle.tasks import BUILTINS, GROUPS, title

        expected = ("jepa", "tracking", "cube", "marker", "airpods", "penspin", "atari")
        self.assertEqual(GROUPS["all"], expected)
        self.assertEqual(GROUPS["robots"], expected[:6])
        self.assertEqual(GROUPS["control"], ("pendulum", "reacher", "atari"))
        self.assertEqual(tuple(BUILTINS), (*expected, "pendulum", "reacher"))
        for index, key in enumerate(expected, 1):
            self.assertEqual(title(key)[0], f"{index:02}")

    def test_source_package_runs_outside_the_checkout_without_installation(self):
        with TemporaryDirectory() as cwd:
            output = subprocess.check_output(
                [sys.executable, "-S", "-m", "trinkle.games", "--help"],
                cwd=cwd,
                env=source_env(),
                text=True,
            )
        self.assertIn("--train-size", output)

    def test_list_does_not_require_mujoco_or_sim(self):
        listing = subprocess.check_output(
            [sys.executable, "-S", "-m", "trinkle", "list"], env=source_env(), text=True
        )
        self.assertIn("Spell JEPA", listing)
        self.assertIn("atari", listing)
        self.assertIn("reacher", listing)

    def test_custom_task_runs_without_installed_simulators(self):
        output = subprocess.check_output(
            [
                sys.executable,
                "-S",
                "-m",
                "trinkle",
                "eval",
                "examples.catch:task",
                "--seeds",
                "3,5",
            ],
            env=source_env(),
            text=True,
        )
        report = json.loads(output)
        self.assertEqual(report["task"], "catch")
        self.assertEqual(report["seeds"], [3, 5])
        self.assertEqual(len(report["trials"]), 2)

    def test_non_tabletop_tasks_do_not_load_external_planner(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                """import sys
from trinkle.tasks import load
load('penspin')
load('atari')
assert 'policy' not in sys.modules
""",
            ],
            check=True,
        )
