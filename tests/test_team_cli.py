"""Run trusted local functions or existing provider transports from a team file."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tests import source_env


class TeamCLI(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.out = self.home / "run"
        self.config = self.home / "team.json"

    def invoke(self, config, *flags):
        self.config.write_text(json.dumps(config))
        return subprocess.run(
            [
                sys.executable,
                "-S",
                "-m",
                "trinkle",
                "optimize",
                "examples.catch:task",
                "--team",
                self.config,
                "--rounds",
                "1",
                "--workers",
                "2",
                "--seed",
                "5",
                "--out",
                self.out,
                *flags,
            ],
            env=source_env(),
            check=False,
            capture_output=True,
            text=True,
        )

    def test_local_team_challenges_with_parallel_trials_then_tests_separately(self):
        config = json.loads(Path("examples/catch-team.json").read_text())
        proc = self.invoke(config, "--defer-test")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(proc.stdout)
        self.assertIsNone(result["test"])
        self.assertEqual(result["accepted"], 1)
        self.assertFalse((self.out / "freeze.json").exists())
        event = json.loads((self.out / "events.jsonl").read_text())
        self.assertEqual(event["phase"], "challenge")
        plan = json.loads((self.out / "plan.json").read_text())
        self.assertTrue(plan["team"]["challenge"])
        self.config.unlink()
        final = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-S",
                    "-m",
                    "trinkle",
                    "test",
                    "examples.catch:task",
                    "--run",
                    self.out,
                    "--workers",
                    "2",
                ],
                env=source_env(),
            )
        )
        self.assertEqual(final["audit"]["passes"], 8)
        self.assertEqual(result["sha256"], final["sha256"])

    def test_strict_config_and_conflicting_flags_fail_before_scoring(self):
        members = json.loads(Path("examples/catch-team.json").read_text())["members"]
        for config, flags in [
            ({"members": members, "chalenge": True}, []),
            ({"members": members, "challenge": "false"}, []),
            ({"members": members, "parallelism": 0}, []),
            ({"members": members, "parallelism": True}, []),
            ({"members": [members[0], members[0]]}, []),
            ({"members": [members[0]]}, []),
            ({"members": [members[0], dict(members[1], api_key="fake-secret")]}, []),
            ({"members": members}, ["--agent", "examples.catch:coach"]),
            ({"members": members}, ["--model", "discarded"]),
            ({"members": members}, ["--retries", "1"]),
        ]:
            with self.subTest(config=config, flags=flags):
                proc = self.invoke(config, *flags)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertNotIn("Traceback", proc.stderr)
                self.assertNotIn("fake-secret", proc.stderr)
                self.assertFalse(self.out.exists())

    def test_two_model_protocols_in_parallel_without_external_requests(self):
        import os
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from unittest.mock import patch

        calls = []
        barrier = threading.Barrier(2, timeout=5)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append(
                    (
                        self.path,
                        body["model"],
                        body["max_output_tokens"]
                        if "input" in body
                        else body["max_tokens"],
                    )
                )
                if self.path == "/v1/responses":
                    result = {
                        "output": [
                            {
                                "type": "message",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": '{"target":"x + speed * seconds"}',
                                    }
                                ],
                            }
                        ]
                    }
                else:
                    result = {
                        "choices": [{"message": {"content": '{"target":"x + speed"}'}}]
                    }
                barrier.wait()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(result).encode())

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}/v1"
            config = {
                "members": [
                    {
                        "name": "alpha",
                        "agent": "chat",
                        "base_url": url,
                        "model": "first",
                    },
                    {
                        "name": "beta",
                        "agent": "responses",
                        "base_url": url,
                        "model": "second",
                        "max_tokens": 500,
                    },
                ]
            }
            try:
                with patch.dict(os.environ, TRINKLE_API_KEY="test-credential"):
                    proc = self.invoke(config, "--max-tokens", "900")
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertCountEqual(
            calls,
            [("/v1/responses", "second", 500), ("/v1/chat/completions", "first", 900)],
        )
        self.assertEqual(json.loads(proc.stdout)["audit"]["passes"], 8)
        event = json.loads((self.out / "events.jsonl").read_text())
        self.assertEqual(event["finalist"], "beta")
        for f in self.out.iterdir():
            self.assertNotIn(b"test-credential", f.read_bytes())
            self.assertNotIn(url.encode(), f.read_bytes())
