"""One disposable, offline Python process per episode. No host fallback."""

import ast
import json
import os
import select
import subprocess
import time
import uuid
from contextlib import contextmanager

from .policy import InvalidPolicy

IMAGE = "python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76"
# This driver runs INSIDE the container. The checkout and secrets are never mounted.
_DRIVER = """
import json, sys
namespace = {}
exec(compile(json.loads(input()), 'policy.py', 'exec'), namespace)
print('ready', flush=True)
for line in sys.stdin:
    result = namespace['act'](json.loads(line))
    print(json.dumps(result, allow_nan=False), flush=True)
"""


def check_module(source):
    # A review filter, not the isolation boundary. Docker enforces isolation.
    if len(source.encode()) > 16384:
        raise InvalidPolicy("Python module exceeds 16 KiB")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        raise InvalidPolicy("Invalid Python syntax") from None
    if not any(isinstance(n, ast.FunctionDef) and n.name == "act" for n in tree.body):
        raise InvalidPolicy("Define act(obs) in the Python file")
    forbidden = {
        "exec",
        "eval",
        "open",
        "input",
        "compile",
        "print",
        "globals",
        "locals",
        "getattr",
        "setattr",
        "vars",
        "breakpoint",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) or (
            isinstance(node, ast.Import) and any(m.name != "math" for m in node.names)
        ):
            raise InvalidPolicy("Only 'import math' is allowed")
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name in forbidden or name.startswith("__"):
                raise InvalidPolicy("Use only numeric policy code")


def _exchange(proc, data, timeout):
    deadline = time.monotonic() + timeout
    pending = memoryview(json.dumps(data, allow_nan=False).encode() + b"\n")
    try:
        while pending:
            if not select.select(
                [], [proc.stdin], [], max(0, deadline - time.monotonic())
            )[1]:
                raise InvalidPolicy("Python policy stopped reading")
            try:
                pending = pending[os.write(proc.stdin.fileno(), pending) :]
            except BlockingIOError:
                continue
    except BrokenPipeError:
        raise InvalidPolicy("Python policy exited early") from None
    result = bytearray()
    while len(result) <= 8192:
        if not select.select(
            [proc.stdout], [], [], max(0, deadline - time.monotonic())
        )[0]:
            raise InvalidPolicy("Python policy timed out")
        chunk = os.read(proc.stdout.fileno(), 8192)
        if not chunk:
            raise InvalidPolicy("Python policy exited without an action")
        result.extend(chunk)
        if b"\n" in result:
            if (
                len(result) > 8192
                or not result.endswith(b"\n")
                or result.count(b"\n") != 1
            ):
                break
            return bytes(result[:-1])
    raise InvalidPolicy("Invalid response size or framing")


@contextmanager
def isolated(source):
    check_module(source)
    name = "trinkle-" + uuid.uuid4().hex
    args = [
        "docker",
        "run",
        "--pull=never",
        "--rm",
        "-i",
        "--name",
        name,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--user=65534:65534",
        "--security-opt=no-new-privileges",
        "--pids-limit=16",
        "--memory=96m",
        "--cpus=1",
        "--ulimit=cpu=30:30",
        "--log-driver=none",
        IMAGE,
        "python",
        "-I",
        "-S",
        "-B",
        "-u",
        "-c",
        _DRIVER,
    ]
    try:
        proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        raise RuntimeError("Python mode requires Docker") from None
    try:
        os.set_blocking(proc.stdin.fileno(), False)
        if _exchange(proc, source, 15) != b"ready":
            raise InvalidPolicy("Invalid policy startup")

        def act(obs):
            try:
                return json.loads(_exchange(proc, obs, 1))
            except (ValueError, RecursionError):
                raise InvalidPolicy(
                    "Expected one finite JSON object per action"
                ) from None

        yield act
    finally:
        proc.stdin.close()
        proc.stdout.close()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        if proc.returncode:
            subprocess.run(
                ["docker", "rm", "-f", name],
                check=False,
                capture_output=True,
                timeout=10,
            )
        if proc.returncode in (125, 126, 127):
            raise RuntimeError(f"Check Docker, then run docker pull {IMAGE}")
