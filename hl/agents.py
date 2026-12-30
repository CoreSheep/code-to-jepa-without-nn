"""Remote proposal transports. A provider receives one prompt per revision."""

import http.client
import json
import os
import pathlib
import re
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Endpoint:
    protocol: str
    url: str
    key: str


PROVIDERS = {
    "openai": Endpoint("responses", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "anthropic": Endpoint(
        "messages", "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY"
    ),
    "deepseek": Endpoint("chat", "https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "zai": Endpoint("chat", "https://api.z.ai/api/paas/v4", "ZAI_API_KEY"),
    "glm": Endpoint("chat", "https://open.bigmodel.cn/api/paas/v4", "GLM_API_KEY"),
}
CUSTOM = ("chat", "responses")
HARNESSES = ("codex", "claude", "hermes", "agy")


def _credential(provider, variable):
    key = os.environ.get(variable, "").strip()
    if provider == "openai" and not key:
        path = pathlib.Path.home() / ".config" / "code-to-jepa" / "openai.key"
        if path.exists():
            info = path.lstat()
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_mode & 0o077
                or info.st_size > 4096
            ):
                raise ValueError(
                    f"Expected a private file owned by you. Check chmod 600 {path}"
                )
            key = path.read_text().strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError(f"Set {variable} to a valid API key")
    return key


@dataclass(frozen=True)
class Remote:
    provider: str
    model: str
    endpoint: Endpoint
    timeout: float
    max_tokens: int

    @property
    def label(self):
        return f"{self.provider}/{self.model}"

    def __call__(self, prompt):
        protocol = self.endpoint.protocol
        key = _credential(self.provider, self.endpoint.key)
        headers = {"Content-Type": "application/json"}
        data = {"model": self.model}
        if protocol == "messages":
            headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
        else:
            headers["Authorization"] = "Bearer " + key
        if protocol == "responses":
            data.update(input=prompt, max_output_tokens=self.max_tokens, store=False)
        else:
            data.update(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_tokens,
            )
        url = urlsplit(self.endpoint.url)
        path = {
            "messages": "messages",
            "responses": "responses",
            "chat": "chat/completions",
        }[protocol]
        client = (
            http.client.HTTPSConnection
            if url.scheme == "https"
            else http.client.HTTPConnection
        )
        conn = client(url.hostname, url.port, timeout=self.timeout)
        try:
            conn.request(
                "POST", url.path.rstrip("/") + "/" + path, json.dumps(data), headers
            )
            reply = conn.getresponse()
            if reply.status != 200:
                raise RuntimeError(
                    f"{self.provider} returned HTTP {reply.status}. Check key, model and quota."
                )
            result = json.loads(reply.read(1_000_000))
            if protocol == "responses":
                if result.get("status", "completed") != "completed":
                    raise RuntimeError(
                        "Incomplete response. Check model and output token budget."
                    )
                text = "".join(
                    part["text"]
                    for item in result["output"]
                    if item["type"] == "message"
                    for part in item["content"]
                    if part["type"] == "output_text"
                )
            elif protocol == "messages":
                if result.get("stop_reason") in ("max_tokens", "refusal"):
                    raise RuntimeError("Incomplete response from the model")
                text = "".join(
                    c["text"] for c in result["content"] if c["type"] == "text"
                )
            else:
                choice = result["choices"][0]
                if choice.get("finish_reason") in ("length", "content_filter"):
                    raise RuntimeError("Incomplete response from the model")
                text = choice["message"]["content"]
            if not isinstance(text, str) or not text.strip() or key in text:
                raise RuntimeError("No usable policy in model response")
            return text
        except (OSError, http.client.HTTPException):
            raise RuntimeError(
                f"{self.provider} connection failed or timed out"
            ) from None
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            RecursionError,
        ):
            raise RuntimeError("Unexpected provider response") from None
        finally:
            conn.close()


def api_agent(provider, model, *, base_url=None, timeout=90, max_tokens=2048):
    if (
        not model
        or model.startswith("-")
        or not 1 <= max_tokens <= 16384
        or not 0 < timeout <= 1800
    ):
        raise ValueError(
            "Provide a model, positive timeout and valid output token limit"
        )
    if provider in CUSTOM:
        url = urlsplit(base_url or "")
        if (
            not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
            or not (
                url.scheme == "https"
                or (
                    url.scheme == "http"
                    and url.hostname in ("localhost", "127.0.0.1", "::1")
                )
            )
        ):
            raise ValueError("Custom endpoints need an HTTPS base URL or localhost")
        endpoint = Endpoint(provider, base_url, "HL_API_KEY")
    elif provider in PROVIDERS and not base_url:
        endpoint = PROVIDERS[provider]
    else:
        raise ValueError("Use chat or responses for custom endpoints")
    _credential(provider, endpoint.key)
    return Remote(provider, model, endpoint, timeout, max_tokens)


@dataclass(frozen=True)
class Command:
    """Trusted local harness or stdin/stdout adapter. No shell interpolation."""

    argv: tuple[str, ...]
    label: str = "command"
    timeout: float = 120
    positional: bool = False

    def __call__(self, prompt):
        argv = [*self.argv, prompt] if self.positional else list(self.argv)
        with tempfile.TemporaryDirectory(prefix="hl-proposal-") as cwd:
            try:
                result = subprocess.run(
                    argv,
                    cwd=cwd,
                    input="" if self.positional else prompt,
                    text=True,
                    check=False,
                    capture_output=True,
                    timeout=self.timeout,
                )
            except (OSError, subprocess.TimeoutExpired, UnicodeError):
                raise RuntimeError(f"{self.label} unavailable or timed out") from None
            if result.returncode or not result.stdout.strip():
                raise RuntimeError(
                    f"{self.label} returned no proposal (exit {result.returncode})"
                )
            return result.stdout.strip()


def cli_agent(name, model=None, *, timeout=120):
    if model and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9./_:@+-]*", model):
        raise ValueError("Invalid CLI model name")
    flags = {
        "codex": [
            "codex",
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
        ],
        "claude": [
            "claude",
            "-p",
            "--output-format",
            "text",
            "--tools",
            "",
            "--strict-mcp-config",
            "--no-session-persistence",
        ],
        "hermes": ["hermes", "chat", "--quiet", "--oneshot", "--safe-mode"],
        "agy": [
            "agy",
            "--sandbox",
            "--disable-slash-commands",
            "--output-format",
            "text",
        ],
    }
    command = flags[name]
    if model:
        command += ["--model", model]
    command.extend({"codex": ["-"], "hermes": ["-q"], "agy": ["--print"]}.get(name, []))
    return Command(
        tuple(command),
        f"{name}/{model or 'default'}",
        timeout,
        name in ("hermes", "agy"),
    )
