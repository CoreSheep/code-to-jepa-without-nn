"""Opt-in, billable SDK checks. Excluded from default unittest discovery."""

import hashlib
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.catch import task as catch
from trinkle import optimize
from trinkle.sdk import sdk_agent
from trinkle.tasks import load

PROVIDER = os.getenv("TRINKLE_TEST_LIVE_SDK")
MODELS = {"openai-sdk": "gpt-5.4-mini", "claude-sdk": "claude-sonnet-4-6"}


@unittest.skipUnless(
    PROVIDER in MODELS, "Select a paid provider with TRINKLE_TEST_LIVE_SDK"
)
class LiveSDK(unittest.TestCase):
    def check_loop(self, task, trials, audit):
        # Bound paid smoke checks to two attempts per task.
        agent = sdk_agent(PROVIDER, MODELS[PROVIDER], retries=0, timeout=180)
        out = Path(self.enterContext(TemporaryDirectory())) / "run"
        result = optimize(
            task, agent, out=out, rounds=2, seed=15, trials=trials, audit=audit
        )
        print(
            f"{PROVIDER} {task.name} | {', '.join(result['decisions'])} | "
            f"baseline {result['baseline_audit']['passes']}/{audit} | "
            f"selected {result['audit']['passes']}/{audit}"
        )
        self.assertEqual(len(result["decisions"]), 2)
        events = [
            json.loads(row) for row in (out / "events.jsonl").read_text().splitlines()
        ]
        self.assertEqual(result["decisions"], [event["decision"] for event in events])
        self.assertTrue(
            {"accept", "reject"}.intersection(result["decisions"]),
            [event.get("error") for event in events],
        )
        frozen = json.loads((out / "freeze.json").read_text())
        self.assertEqual(
            hashlib.sha256((out / "best.json").read_bytes()).hexdigest(),
            frozen["sha256"],
        )
        reports = json.loads((out / "audit.json").read_text())
        self.assertEqual(len(frozen["seeds"]), audit)
        for policy in ("baseline", "selected"):
            self.assertEqual(reports[policy]["seeds"], frozen["seeds"])
        if not result["accepted"]:
            self.assertEqual(
                (out / "best.json").read_bytes(), (out / "initial.json").read_bytes()
            )

    def test_catch(self):
        self.check_loop(catch, trials=6, audit=16)

    def test_jepa(self):
        self.check_loop(load("jepa"), trials=3, audit=5)

    def test_mujoco(self):
        self.check_loop(load("penspin"), trials=3, audit=5)
