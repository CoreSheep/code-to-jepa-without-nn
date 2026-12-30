"""Exercise the optional agent SDKs without provider accounts or paid calls."""

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from examples.catch import task
from trinkle import optimize
from trinkle.__main__ import agent_for, parser
from trinkle.sdk import SDKAgent, sdk_agent

MODELS = {"openai-sdk": "gpt-5.4-mini", "claude-sdk": "claude-sonnet-4-6"}
KEY = "offline-placeholder"
EDIT = '{"target":"x + speed * seconds"}'


def from_cli(agent, *flags):
    args = [
        "optimize",
        "examples.catch:task",
        "--agent",
        agent,
        "--model",
        MODELS[agent],
    ]
    return agent_for(parser().parse_args([*args, "--max-tokens", "2048", *flags]))


class AgentSDKs(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ, {"HOME": str(self.home), "PATH": os.defpath}, clear=True
            )
        )

    @unittest.skipUnless(
        find_spec("agents") and find_spec("claude_agent_sdk"), "Install both SDK extras"
    )
    def test_both_sdks_compete_in_one_team_on_loopback(self):
        from dataclasses import replace

        import claude_agent_sdk as sdk

        from trinkle.agents import PROVIDERS

        os.environ.update(OPENAI_API_KEY=KEY, ANTHROPIC_API_KEY=KEY)
        options = sdk.ClaudeAgentOptions

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                route = self.path.split("?")[0]
                if route == "/v1/messages" and task.goal in json.dumps(body):
                    mime, data = "text/event-stream", claude_stream(body["model"])
                elif route == "/v1/responses":
                    mime, data = (
                        "application/json",
                        json.dumps(openai_response()).encode(),
                    )
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        config = self.home / "team.json"
        config.write_text(
            json.dumps(
                {
                    "members": [
                        {"name": name, "agent": name, "model": model, "retries": 0}
                        for name, model in MODELS.items()
                    ]
                }
            )
        )
        team = agent_for(
            parser().parse_args(
                ["optimize", "examples.catch:task", "--team", str(config)]
            )
        )
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            url = f"http://127.0.0.1:{server.server_port}"

            def local(**kwargs):
                kwargs["env"]["ANTHROPIC_BASE_URL"] = url
                return options(**kwargs)

            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with (
                    patch.object(sdk, "ClaudeAgentOptions", local),
                    patch.dict(
                        PROVIDERS, openai=replace(PROVIDERS["openai"], url=url + "/v1")
                    ),
                ):
                    result = optimize(
                        task, team, out=self.home / "pair", seed=15, rounds=1
                    )
            finally:
                server.shutdown()
                thread.join()
        # The two real SDKs return the same rule. It should be simulated once.
        self.assertEqual(result["team"]["openai-sdk"]["accepted"], 1)
        self.assertEqual(result["team"]["claude-sdk"]["duplicate"], 1)
        self.assertEqual(result["audit"]["passes"], 8)

    def test_configuration_fails_before_a_trial(self):
        for name in ("openai-sdk", "claude-sdk"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "custom endpoints"):
                    from_cli(name, "--base-url", "https://example.com")
                with self.assertRaisesRegex(ValueError, "Invalid SDK model"):
                    sdk_agent(name, "two words")
                with (
                    patch("trinkle.sdk.find_spec", return_value=None),
                    self.assertRaisesRegex(ValueError, f"'{name}' extra"),
                ):
                    from_cli(name)
                with (
                    patch("trinkle.sdk.find_spec", return_value=True),
                    self.assertRaisesRegex(ValueError, "API_KEY"),
                ):
                    from_cli(name)

    def test_private_file_and_redaction(self):
        path = self.home / ".config/trinkle/anthropic.key"
        path.parent.mkdir(parents=True)
        path.write_text(KEY)
        path.chmod(0o600)
        with patch("trinkle.sdk.find_spec", return_value=True):
            agent = from_cli("claude-sdk", "--retries", "0")
        self.assertNotIn(KEY, repr(agent))
        with patch.object(SDKAgent, "_propose", return_value=KEY) as call:
            with self.assertRaisesRegex(RuntimeError, "no usable policy"):
                agent("prompt")
            call.assert_awaited_once_with("prompt", KEY)
        for error, expected in [
            (TimeoutError(KEY), "timed out"),
            (ValueError(KEY), "failed"),
        ]:
            with patch.object(SDKAgent, "_propose", side_effect=error):
                with self.assertRaisesRegex(RuntimeError, expected) as caught:
                    agent("prompt")
                self.assertNotIn(KEY, str(caught.exception))

    def run_loop(self, name):
        agent = from_cli(name)
        self.assertEqual(agent.label, name + "/" + MODELS[name])
        out = self.home / "run"
        result = optimize(task, agent, out=out, rounds=1, trials=6, audit=5, seed=15)
        self.assertEqual(result["decisions"], ["accept"])
        self.assertEqual(result["audit"]["passes"], 5)
        self.assertFalse(any(KEY.encode() in f.read_bytes() for f in out.iterdir()))

    @unittest.skipUnless(find_spec("agents"), "Install the openai-sdk extra")
    def test_openai_agents_runner(self):
        import httpx2 as httpx
        import openai

        os.environ["OPENAI_API_KEY"] = KEY
        requests = []
        client = openai.AsyncOpenAI

        def respond(request):
            requests.append(request)
            if len(requests) == 1:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "3"},
                    json={
                        "error": {"type": "rate_limit_error", "message": "slow down"}
                    },
                )
            return httpx.Response(
                200,
                json=openai_response(),
            )

        def offline(**kwargs):
            return client(
                **kwargs,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
            )

        with (
            patch.object(openai, "AsyncOpenAI", offline),
            patch("trinkle.sdk.sleep") as wait,
            self.assertLogs("trinkle.sdk", level="WARNING"),
        ):
            self.run_loop("openai-sdk")
        wait.assert_awaited_once_with(3)
        first, request = requests
        self.assertEqual(
            json.loads(first.content)["input"], json.loads(request.content)["input"]
        )
        self.assertEqual(str(request.url), "https://api.openai.com/v1/responses")
        self.assertEqual(request.headers["Authorization"], "Bearer " + KEY)
        body = json.loads(request.content)
        self.assertEqual(body["model"], MODELS["openai-sdk"])
        self.assertEqual(body["max_output_tokens"], 2048)
        self.assertFalse(body["store"])
        self.assertFalse(body.get("tools"))
        self.assertIn(b"Intercept a moving object", request.content)

    @unittest.skipUnless(find_spec("claude_agent_sdk"), "Install the claude-sdk extra")
    def test_claude_sdk_bundled_cli(self):
        import claude_agent_sdk as sdk

        os.environ["ANTHROPIC_API_KEY"] = KEY
        options = sdk.ClaudeAgentOptions
        sent = []
        workdirs = []

        class Messages(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                if self.path.split("?")[0] != "/v1/messages":
                    self.send_error(404)
                    return
                if task.goal not in json.dumps(body):
                    self.send_error(404)
                    return
                sent.append((self.headers.get("x-api-key"), body))
                if len(sent) == 1:
                    self.send_response(529)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(
                        b'{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}'
                    )
                    return
                data = claude_stream(body["model"])
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        def offline(**kwargs):
            workdirs.append(Path(kwargs["cwd"]))
            kwargs["env"]["ANTHROPIC_BASE_URL"] = (
                f"http://127.0.0.1:{server.server_port}"
            )
            return options(**kwargs)

        with ThreadingHTTPServer(("127.0.0.1", 0), Messages) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                with (
                    patch.object(sdk, "ClaudeAgentOptions", offline),
                    patch("trinkle.sdk.sleep") as wait,
                    self.assertLogs("trinkle.sdk", level="WARNING"),
                ):
                    self.run_loop("claude-sdk")
            finally:
                server.shutdown()
        wait.assert_awaited_once()
        self.assertEqual(len(set(workdirs)), 2)
        self.assertFalse(any(directory.exists() for directory in workdirs))
        (_, first), (key, body) = sent
        self.assertEqual(first["model"], body["model"])
        self.assertEqual(key, KEY)
        self.assertEqual(body["model"], MODELS["claude-sdk"])
        self.assertEqual(body["max_tokens"], 2048)
        self.assertFalse(body.get("tools"))

    @unittest.skipUnless(find_spec("claude_agent_sdk"), "Install the claude-sdk extra")
    def test_claude_transport_error_and_terminal_message(self):
        from claude_agent_sdk import ResultError, ResultMessage

        os.environ["ANTHROPIC_API_KEY"] = KEY
        agent = from_cli("claude-sdk")
        attempts = []

        async def query(*, prompt, options):
            attempts.append(prompt)
            if len(attempts) == 1:
                raise ResultError(
                    KEY,
                    {
                        "terminal_reason": "api_error",
                        "result": "Connection refused (ECONNREFUSED)",
                    },
                )
            if len(attempts) == 2:
                yield ResultMessage(
                    "error", 0, 0, True, 1, "test", api_error_status=503
                )
            else:
                yield ResultMessage("success", 0, 0, False, 1, "test", result=EDIT)

        with (
            patch("claude_agent_sdk.query", query),
            patch("trinkle.sdk.sleep") as wait,
            self.assertLogs("trinkle.sdk") as logs,
        ):
            self.assertEqual(agent("prompt"), EDIT)
        self.assertEqual(attempts, ["prompt"] * 3)
        self.assertEqual(wait.await_count, 2)
        self.assertNotIn(KEY, str(logs.output))

    @unittest.skipUnless(find_spec("claude_agent_sdk"), "Install the claude-sdk extra")
    def test_claude_api_error_is_redacted(self):
        from claude_agent_sdk import ResultError

        os.environ["ANTHROPIC_API_KEY"] = KEY
        agent = from_cli("claude-sdk")
        error = ResultError(
            KEY, {"api_error_status": 400, "result": "Insufficient credit balance"}
        )
        with (
            patch("claude_agent_sdk.query", side_effect=error) as query,
            self.assertRaisesRegex(RuntimeError, "HTTP 400.*credit balance") as caught,
        ):
            agent("prompt")
        query.assert_called_once()
        self.assertNotIn(KEY, str(caught.exception))


def openai_response():
    return {
        "id": "resp_test",
        "object": "response",
        "created_at": 1,
        "model": MODELS["openai-sdk"],
        "status": "completed",
        "tools": [],
        "output": [
            {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": EDIT, "annotations": []}],
            }
        ],
    }


def claude_stream(model):
    message = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "content": [],
        "model": model,
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 42, "output_tokens": 1},
    }
    events = [
        {"type": "message_start", "message": message},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": EDIT},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 20},
        },
        {"type": "message_stop"},
    ]
    return "".join(
        f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events
    ).encode()
