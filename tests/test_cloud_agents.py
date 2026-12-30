"""Exercise the CLI, HTTP requests and policy selection without cloud credentials."""

import http.client
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from examples.catch import task
from trinkle import optimize
from trinkle.__main__ import agent_for, parser
from trinkle.agents import api_agent

# Independent wire contracts. Only the socket destination changes in these tests.
CASES = {
    "kimi": (
        "MOONSHOT_API_KEY",
        "moonshot.key",
        "kimi-k3.1-pro",
        "api.moonshot.ai",
        "/v1/chat/completions",
    ),
    "minimax": (
        "MINIMAX_API_KEY",
        "minimax.key",
        "MiniMax-M4",
        "api.minimax.io",
        "/anthropic/v1/messages",
    ),
    "gemini": (
        "GEMINI_API_KEY",
        "gemini.key",
        "gemini-3.8-flash",
        "generativelanguage.googleapis.com",
        "/v1beta/models/gemini-3.8-flash:generateContent",
    ),
}


def reply(provider, policy):
    if provider == "kimi":
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"reasoning_content": "ignored", "content": policy},
                }
            ]
        }
    if provider == "minimax":
        return {
            "stop_reason": "end_turn",
            "content": [
                {"type": "thinking", "thinking": "ignored"},
                {"type": "text", "text": policy},
            ],
        }
    return {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        {"thought": True, "text": "ignored"},
                        {"text": policy[:10]},
                        {"text": policy[10:]},
                    ]
                },
            }
        ]
    }


class CloudProviders(unittest.TestCase):
    def test_native_agents_send_real_http_and_optimize_a_policy(self):
        requests = []

        class Server(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["content-length"]))
                requests.append((self.path, self.headers, json.loads(raw)))
                answer = reply(provider, '{"target":"x + speed * seconds"}')
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(answer).encode())

        server = self.enterContext(HTTPServer(("127.0.0.1", 0), Server))
        d = self.enterContext(TemporaryDirectory())
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        for provider, (key, _, model, host, path) in CASES.items():
            with (
                self.subTest(provider=provider),
                patch.dict(os.environ, {key: "offline-placeholder"}, clear=True),
                patch(
                    "http.client.HTTPSConnection",
                    side_effect=lambda hostname, port, timeout: (
                        http.client.HTTPConnection(
                            *server.server_address, timeout=timeout
                        )
                    ),
                ) as connect,
            ):
                args = parser().parse_args(
                    [
                        "optimize",
                        "examples.catch:task",
                        "--agent",
                        provider,
                        "--model",
                        model,
                        "--max-tokens",
                        "8192",
                    ]
                )
                agent = agent_for(args)
                out = Path(d) / provider
                result = optimize(task, agent, out=out, seed=15, rounds=1)
                self.assertEqual(result["accepted"], 1)
                self.assertEqual(result["audit"]["passes"], 8)
                connect.assert_called_once_with(host, None, timeout=120)
                url, headers, body = requests.pop()
                self.assertEqual(url, path)
                self.assertNotIn("offline-placeholder", json.dumps(body))
                self.assertFalse(
                    any(b"offline-placeholder" in f.read_bytes() for f in out.iterdir())
                )
                if provider == "gemini":
                    self.assertEqual(headers["x-goog-api-key"], "offline-placeholder")
                    self.assertNotIn("Authorization", headers)
                    self.assertEqual(body["generationConfig"]["maxOutputTokens"], 8192)
                    prompt = body["contents"][0]["parts"][0]["text"]
                else:
                    self.assertEqual(
                        headers["Authorization"], "Bearer offline-placeholder"
                    )
                    self.assertEqual(body["model"], model)
                    self.assertEqual(body["max_tokens"], 8192)
                    prompt = body["messages"][0]["content"]
                self.assertIn("feedback", prompt)

    def test_key_isolation_and_private_files(self):
        for provider, (key, filename, model, _, _) in CASES.items():
            with (
                self.subTest(provider=provider),
                TemporaryDirectory() as d,
                patch.dict(
                    os.environ, {"HOME": d, "TRINKLE_API_KEY": "other"}, clear=True
                ),
            ):
                with self.assertRaisesRegex(ValueError, key):
                    api_agent(provider, model)
                path = Path(d) / ".config/trinkle" / filename
                path.parent.mkdir(parents=True)
                path.write_text("fixture")
                path.chmod(0o644)
                with self.assertRaisesRegex(ValueError, "private file"):
                    api_agent(provider, model)
                path.chmod(0o600)
                self.assertNotIn("fixture", repr(api_agent(provider, model)))
                path.chmod(0o644)
                os.environ[key] = "override"
                self.assertEqual(api_agent(provider, model).model, model)
                with self.assertRaisesRegex(ValueError, "custom endpoints"):
                    api_agent(provider, model, base_url="https://example.org/v1")

    def test_reject_incomplete_and_blocked_answers(self):
        for provider, reason in [
            ("kimi", "length"),
            ("minimax", "max_tokens"),
            ("gemini", "MAX_TOKENS"),
            ("gemini", "SAFETY"),
        ]:
            key, _, model, _, _ = CASES[provider]
            with (
                self.subTest(provider=provider, reason=reason),
                patch.dict(os.environ, {key: "placeholder"}, clear=True),
                patch("http.client.HTTPSConnection") as conn,
            ):
                response = conn.return_value.getresponse.return_value
                response.status = 200
                payload = reply(provider, "{}")
                if provider == "kimi":
                    payload["choices"][0]["finish_reason"] = reason
                elif provider == "minimax":
                    payload["stop_reason"] = reason
                else:
                    payload["candidates"][0]["finishReason"] = reason
                response.read.return_value = json.dumps(payload)
                with self.assertRaises(RuntimeError):
                    api_agent(provider, model)("prompt")

    def test_gemini_ignores_private_thoughts_and_rejects_missing_policy(self):
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "placeholder"}, clear=True),
            patch("http.client.HTTPSConnection") as conn,
        ):
            agent = api_agent("gemini", "models/gemini-3.8-flash")
            self.assertEqual(agent.model, "gemini-3.8-flash")
            response = conn.return_value.getresponse.return_value
            response.status = 200
            for payload in [
                {"promptFeedback": {"blockReason": "SAFETY"}},
                reply("gemini", ""),
                reply("gemini", "placeholder"),
            ]:
                response.read.return_value = json.dumps(payload)
                with self.assertRaises(RuntimeError) as error:
                    agent("prompt")
                self.assertNotIn("placeholder", str(error.exception))

    def test_custom_chat_does_not_inherit_the_moonshot_key(self):
        with (
            patch.dict(os.environ, {"MOONSHOT_API_KEY": "placeholder"}, clear=True),
            self.assertRaisesRegex(ValueError, "TRINKLE_API_KEY"),
        ):
            api_agent("chat", "model", base_url="https://example.org/v1")

    def test_gemini_model_cannot_modify_the_request_path(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "placeholder"}, clear=True):
            for name in (
                "../models/foo",
                "foo?key=other",
                "foo:generateContent",
                "models/foo/bar",
            ):
                with self.assertRaises(ValueError):
                    api_agent("gemini", name)
