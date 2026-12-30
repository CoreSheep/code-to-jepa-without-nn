"""Retry behavior is testable without installing either SDK or using an API key."""

import asyncio
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import call, patch

from examples.catch import task
from trinkle import optimize
from trinkle.__main__ import agent_for, parser
from trinkle.sdk import SDKAgent, sdk_agent

KEY = "offline-placeholder"
EDIT = '{"target":"x + speed * seconds"}'


def failure(status, *, code=None, headers=None):
    exc = RuntimeError(KEY)
    exc.status_code = status
    exc.code = code
    exc.response = SimpleNamespace(headers=headers or {})
    return exc


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "OPENAI_API_KEY": KEY,
                    "ANTHROPIC_API_KEY": KEY,
                    "HOME": str(self.home),
                },
                clear=True,
            )
        )
        self.enterContext(patch("trinkle.sdk.find_spec", return_value=True))
        self.sleep = self.enterContext(patch("trinkle.sdk.sleep"))
        self.propose = self.enterContext(patch.object(SDKAgent, "_propose"))

    def test_same_proposal_retried_without_extra_round_or_audit(self):
        for name in ("openai-sdk", "claude-sdk"):
            with self.subTest(name=name):
                self.sleep.reset_mock()
                self.propose.reset_mock()
                self.propose.side_effect = [
                    ConnectionResetError(KEY),
                    TimeoutError(KEY),
                    EDIT,
                ]
                out = self.home / name
                with self.assertLogs("trinkle.sdk", level="WARNING") as logs:
                    summary = optimize(
                        task, sdk_agent(name, "model"), out=out, rounds=1, seed=15
                    )
                self.assertNotIn(KEY, str(logs.output))
                self.assertEqual(
                    self.propose.await_args_list, [self.propose.await_args] * 3
                )
                self.assertEqual(summary["decisions"], ["accept"])
                self.assertEqual(
                    len((out / "events.jsonl").read_text().splitlines()), 1
                )
                self.assertEqual(summary["audit"]["passes"], 8)
                for seed in json.loads((out / "freeze.json").read_text())["seeds"]:
                    self.assertNotIn(str(seed), self.propose.await_args.args[0])
                self.assertEqual(self.sleep.await_count, 2)
                for i, wait in enumerate(self.sleep.await_args_list):
                    self.assertGreaterEqual(wait.args[0], 0.5 * 2**i)
                    self.assertLessEqual(wait.args[0], 2**i)

    def test_http_delays_and_exhaustion(self):
        self.propose.side_effect = [
            failure(429, headers={"retry-after": "5"}),
            failure(503, headers={"retry-after-ms": "750"}),
            failure(529),
        ]
        agent = sdk_agent("openai-sdk", "model")
        with (
            self.assertLogs("trinkle.sdk", level="WARNING"),
            self.assertRaisesRegex(RuntimeError, "HTTP 529") as caught,
        ):
            agent("prompt")
        self.assertNotIn(KEY, str(caught.exception))
        self.assertEqual(self.sleep.await_args_list, [call(5), call(0.75)])
        self.assertEqual(self.propose.await_count, 3)

    def test_provider_date_and_malformed_delay(self):
        agent = sdk_agent("openai-sdk", "model")
        self.propose.side_effect = [
            failure(408, headers={"retry-after": "Thu, 01 Jan 1970 00:17:00 GMT"}),
            failure(500, headers={"retry-after": "not a date"}),
            EDIT,
        ]
        with patch("trinkle.sdk.time", return_value=1000), self.assertLogs("trinkle.sdk"):
            self.assertEqual(agent("prompt"), EDIT)
        first, second = self.sleep.await_args_list
        self.assertEqual(first, call(20))
        self.assertTrue(1 <= second.args[0] <= 2)

    def test_rejected_output_is_not_a_transport_failure(self):
        agent = sdk_agent("openai-sdk", "model")
        self.propose.return_value = "{}"
        summary = optimize(task, agent, out=self.home / "invalid", rounds=1)
        self.assertEqual(summary["decisions"], ["invalid"])
        self.propose.assert_awaited_once()
        self.sleep.assert_not_awaited()

    def test_permanent_failures_cancellation_and_long_wait_never_retry(self):
        errors = [
            failure(400),
            failure(401),
            failure(403),
            failure(404),
            failure(429, code="insufficient_quota"),
            failure(503, headers={"x-should-retry": "false"}),
            failure(429, headers={"retry-after": "300"}),
            ValueError(KEY),
            asyncio.CancelledError(),
        ]
        agent = sdk_agent("claude-sdk", "model")
        for exc in errors:
            with self.subTest(exc=type(exc)):
                self.propose.reset_mock()
                self.propose.side_effect = exc
                expected = (
                    asyncio.CancelledError
                    if isinstance(exc, asyncio.CancelledError)
                    else RuntimeError
                )
                with self.assertRaises(expected) as caught:
                    agent("prompt")
                self.assertNotIn(KEY, str(caught.exception))
                self.propose.assert_awaited_once()
        self.sleep.assert_not_awaited()

    def test_retry_limit_and_cli_scope(self):
        for value in (-1, 6, True, 1.5):
            with self.assertRaisesRegex(ValueError, "retries"):
                sdk_agent("openai-sdk", "model", retries=value)
        args = parser().parse_args(
            [
                "optimize",
                "penspin",
                "--agent",
                "claude-sdk",
                "--model",
                "model",
                "--retries",
                "0",
            ]
        )
        self.propose.side_effect = TimeoutError(KEY)
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            agent_for(args)("prompt")
        self.propose.assert_awaited_once()
        self.sleep.assert_not_awaited()
        args.agent = "openai"
        with self.assertRaisesRegex(ValueError, "--retries"):
            agent_for(args)

    def test_exhaustion_leaves_the_last_accepted_policy_intact(self):
        out = self.home / "interrupted"
        self.propose.side_effect = [EDIT, failure(502), failure(502)]
        agent = sdk_agent("openai-sdk", "model", retries=1)
        with (
            self.assertLogs("trinkle.sdk", level="WARNING"),
            self.assertRaisesRegex(RuntimeError, "HTTP 502"),
        ):
            optimize(task, agent, out=out, rounds=2, seed=15)
        self.assertEqual(json.loads((out / "best.json").read_text()), json.loads(EDIT))
        self.assertEqual(
            json.loads((out / "events.jsonl").read_text())["decision"], "accept"
        )
        self.assertFalse((out / "audit.json").exists())
        self.assertFalse(any(KEY.encode() in f.read_bytes() for f in out.iterdir()))
