"""Loopback HTTP exercises the real transports without sending keys to a provider."""

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from trinkle.agents import api_agent


class Providers(unittest.TestCase):
    def test_openai_protocol_api_key_and_private_prompt(self):
        requests = []

        class Server(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                content = json.loads(
                    self.rfile.read(int(self.headers["content-length"]))
                )
                requests.append((self.path, self.headers["Authorization"], content))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(
                    b'{"output":[{"type":"message","content":[{"type":"output_text","text":"{}"}]}]}'
                )

        with HTTPServer(("127.0.0.1", 0), Server) as server:
            t = threading.Thread(target=server.handle_request, daemon=True)
            t.start()
            url = f"http://127.0.0.1:{server.server_port}/v1"
            with patch.dict(os.environ, {"TRINKLE_API_KEY": "fake-test-key"}):
                agent = api_agent("responses", "chosen-model", base_url=url)
                self.assertEqual(agent("prompt"), "{}")
            t.join(2)
        path, token, body = requests[0]
        self.assertEqual(path, "/v1/responses")
        self.assertEqual(token, "Bearer fake-test-key")
        self.assertEqual(body["model"], "chosen-model")
        self.assertFalse(body["store"])
        self.assertNotIn("fake-test-key", repr(agent))

    def test_api_protocols_use_the_selected_model_and_provider_only(self):
        from trinkle.agents import PROVIDERS

        for provider, endpoint in PROVIDERS.items():
            fake = "provider-test-credential"
            with (
                self.subTest(provider=provider),
                patch.dict(os.environ, {endpoint.key: fake}, clear=True),
                patch("http.client.HTTPSConnection") as https,
            ):
                response = https.return_value.getresponse.return_value
                response.status = 200
                response.read.return_value = json.dumps(
                    {
                        "candidates": [
                            {
                                "finishReason": "STOP",
                                "content": {"parts": [{"text": "ok"}]},
                            }
                        ],
                        "content": [{"type": "text", "text": "ok"}],
                        "choices": [{"message": {"content": "ok"}}],
                        "output": [
                            {
                                "type": "message",
                                "content": [{"type": "output_text", "text": "ok"}],
                            }
                        ],
                    }
                )
                self.assertEqual(
                    api_agent(provider, "my-model", max_tokens=512)("prompt"), "ok"
                )
                method, path, body, headers = https.return_value.request.call_args.args
                self.assertEqual(method, "POST")
                self.assertIn(https.call_args.args[0], endpoint.url)
                spec = json.loads(body)
                self.assertNotIn(fake, body)
                if provider == "gemini":
                    self.assertEqual(headers["x-goog-api-key"], fake)
                    self.assertEqual(path, "/v1beta/models/my-model:generateContent")
                    self.assertEqual(spec["generationConfig"]["maxOutputTokens"], 512)
                    continue
                self.assertEqual(spec["model"], "my-model")
                if provider == "anthropic":
                    self.assertEqual(headers["x-api-key"], fake)
                else:
                    self.assertEqual(headers["Authorization"], "Bearer " + fake)
                ending = {
                    "anthropic": "/messages",
                    "minimax": "/messages",
                    "openai": "/responses",
                }.get(provider, "/chat/completions")
                self.assertTrue(path.endswith(ending))
                self.assertEqual(
                    spec.get("max_tokens", spec.get("max_output_tokens")), 512
                )

    def test_errors_do_not_expose_credentials_or_follow_redirects(self):
        secret = "fake-test-credential"
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": secret}, clear=True),
            patch("http.client.HTTPSConnection") as https,
        ):
            response = https.return_value.getresponse.return_value
            response.status = 307
            response.read.return_value = secret
            with self.assertRaisesRegex(RuntimeError, "HTTP 307") as error:
                api_agent("openai", "my-model")("prompt")
            self.assertNotIn(secret, str(error.exception))
            self.assertEqual(https.return_value.request.call_count, 1)
            response.read.assert_not_called()
            for provider, url in (
                ("chat", "http://example.org"),
                ("openai", "https://example.org"),
                ("chat", "https://example.org"),
            ):
                with self.assertRaises(ValueError):
                    api_agent(provider, "my-model", base_url=url)

    def test_openai_key_file_must_be_private_and_env_takes_precedence(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as d, patch.dict(os.environ, {"HOME": d}, clear=True):
            path = Path(d) / ".config/trinkle/openai.key"
            path.parent.mkdir(parents=True)
            path.write_text("test-only-key")
            path.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "private file"):
                api_agent("openai", "model")
            with patch.dict(os.environ, {"OPENAI_API_KEY": "test-env-key"}):
                self.assertEqual(api_agent("openai", "model").label, "openai/model")
            path.chmod(0o600)
            self.assertNotIn("test-only-key", repr(api_agent("openai", "model")))

    def test_legacy_key_files_are_only_used_when_the_new_file_is_missing(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from trinkle.agents import _credential

        with TemporaryDirectory() as d, patch.dict(os.environ, {"HOME": d}, clear=True):
            old = Path(d) / ".config/code-to-jepa/openai.key"
            new = Path(d) / ".config/trinkle/openai.key"
            old.parent.mkdir(parents=True)
            old.write_text("legacy-placeholder")
            old.chmod(0o600)
            self.assertEqual(
                _credential("openai", "OPENAI_API_KEY"), "legacy-placeholder"
            )
            previous = Path(d) / ".config/lenat/openai.key"
            previous.parent.mkdir()
            previous.write_text("previous-placeholder")
            previous.chmod(0o600)
            self.assertEqual(
                _credential("openai", "OPENAI_API_KEY"), "previous-placeholder"
            )
            new.parent.mkdir()
            new.write_text("current-placeholder")
            new.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "private file"):
                _credential("openai", "OPENAI_API_KEY")
            new.chmod(0o600)
            self.assertEqual(
                _credential("openai", "OPENAI_API_KEY"), "current-placeholder"
            )

    def test_custom_key_migration_is_scoped_to_custom_endpoints(self):
        from tempfile import TemporaryDirectory

        from trinkle.agents import _credential

        with (
            TemporaryDirectory() as home,
            patch.dict(os.environ, {"HL_API_KEY": "legacy", "HOME": home}, clear=True),
        ):
            self.assertEqual(_credential("chat", "TRINKLE_API_KEY"), "legacy")
            os.environ["LENAT_API_KEY"] = "previous"
            self.assertEqual(_credential("chat", "TRINKLE_API_KEY"), "previous")
            os.environ["TRINKLE_API_KEY"] = "current"
            self.assertEqual(_credential("responses", "TRINKLE_API_KEY"), "current")
            with self.assertRaisesRegex(ValueError, "ANTHROPIC_API_KEY"):
                _credential("anthropic", "ANTHROPIC_API_KEY")

    def test_cli_harness_contract(self):
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from trinkle.agents import HARNESSES, cli_agent

        with TemporaryDirectory() as d, patch.dict(os.environ, {"PATH": d}):
            for name in HARNESSES:
                exe = Path(d) / name
                exe.write_text(
                    f"#!{sys.executable}\nimport json,sys,os\nprint(json.dumps([sys.argv[1:],sys.stdin.read(),os.getcwd()]))\n"
                )
                exe.chmod(0o700)
                prompt = "Return code\n$(ignored)"
                args, data, cwd = json.loads(cli_agent(name, "selected")(prompt))
                self.assertEqual(args[args.index("--model") + 1], "selected")
                self.assertEqual(
                    prompt, args[-1] if name in ("hermes", "agy") else data
                )
                self.assertFalse(Path(cwd).exists())
