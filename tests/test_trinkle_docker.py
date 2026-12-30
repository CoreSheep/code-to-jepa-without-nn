"""Opt-in integration tests. No API credentials, network or downloads required."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from examples.catch import task
from trinkle import AgentTeam, InvalidPolicy, TeamMember, evaluate, optimize
from trinkle.tasks import load


class Isolation(unittest.TestCase):
    def test_missing_docker_never_runs_user_code_on_the_host(self):
        with (
            patch.dict(os.environ, {"PATH": ""}),
            self.assertRaisesRegex(RuntimeError, "Docker"),
        ):
            evaluate(task, [7], task.baseline(python=True))


@unittest.skipUnless(
    os.getenv(
        "TRINKLE_TEST_DOCKER",
        os.getenv("LENAT_TEST_DOCKER", os.getenv("HL_TEST_DOCKER")),
    )
    == "1",
    "Set TRINKLE_TEST_DOCKER=1 to run disposable containers",
)
class DockerIntegration(unittest.TestCase):
    def test_team_scores_complete_modules_with_the_same_isolation(self):
        good = (
            "def act(obs): return {'target': obs['x'] + obs['speed'] * obs['seconds']}"
        )
        team = AgentTeam(
            [
                TeamMember("bad", lambda _: "import os\ndef act(obs): return {}"),
                TeamMember("good", lambda _: good),
            ]
        )
        with TemporaryDirectory() as d:
            out = Path(d) / "catch"
            result = optimize(
                task, team, out=out, python=True, rounds=1, seed=4, trials=2, audit=2
            )
            self.assertEqual(result["team"]["bad"]["invalid"], 1)
            self.assertEqual(result["team"]["good"]["accepted"], 1)
            self.assertEqual(result["audit"]["passes"], 2)
            self.assertEqual((out / "best.py").read_text().strip(), good)

    def test_state_is_reset_and_invalid_actions_are_rejected(self):
        source = """
count = 0

def act(obs):
    global count
    count += 1
    return {"target": obs["x"] + obs["speed"] * obs["seconds"] + count - 1}
"""
        self.assertEqual(evaluate(task, [7, 9], source).passes, 2)
        for body in ("return {'target': 50}", "while True: pass", "return 3"):
            with self.subTest(body=body), self.assertRaises(InvalidPolicy):
                evaluate(task, [7], "def act(obs): " + body)

    def test_recover_a_deliberately_mistimed_mujoco_launch(self):
        # A controlled fixture for acceptance, not evidence of beating the published policy.
        spin = load("penspin")
        source = spin.baseline(python=True)
        slow = source.replace("14.0", "10.0")
        with TemporaryDirectory() as d:
            out = Path(d) / "spin"
            result = optimize(
                spin,
                lambda prompt: source,
                out=out,
                initial=slow,
                python=True,
                rounds=1,
                seed=15,
                trials=2,
                audit=2,
            )
            self.assertEqual(result["accepted"], 1)
            self.assertEqual(result["baseline_audit"]["passes"], 0)
            self.assertEqual(result["audit"]["passes"], 2)
            self.assertIn(
                "confirmation", json.loads((out / "events.jsonl").read_text())
            )
            self.assertEqual((out / "best.py").read_text(), source)
