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
    "kimi": Endpoint("chat", "https://api.moonshot.ai/v1", "MOONSHOT_API_KEY"),
    "minimax": Endpoint(
        "messages", "https://api.minimax.io/anthropic/v1", "MINIMAX_API_KEY"
    ),
    "gemini": Endpoint(
        "generateContent",
        "https://generativelanguage.googleapis.com/v1beta",
        "GEMINI_API_KEY",
    ),
    "zai": Endpoint("chat", "https://api.z.ai/api/paas/v4", "ZAI_API_KEY"),
    "glm": Endpoint("chat", "https://open.bigmodel.cn/api/paas/v4", "GLM_API_KEY"),
}
# Only fixed destinations may read a local key file.
_KEY_FILES = {
    "openai": "openai.key",
    "anthropic": "anthropic.key",
    "kimi": "moonshot.key",
    "minimax": "minimax.key",
    "gemini": "gemini.key",
}
CUSTOM = ("chat", "responses")
HARNESSES = ("codex", "claude", "hermes", "agy")


def _credential(provider, variable):
    key = os.environ.get(variable, "").strip()
    if provider in CUSTOM and variable not in os.environ:
        key = os.environ.get("LENAT_API_KEY", os.environ.get("HL_API_KEY", "")).strip()
    if provider in _KEY_FILES and not key:
        config = pathlib.Path.home() / ".config"
        for directory in ("trinkle", "lenat", "code-to-jepa"):
            path = config / directory / _KEY_FILES[provider]
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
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
            break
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

    def _request(self, prompt, key):
        protocol = self.endpoint.protocol
        headers = {"Content-Type": "application/json"}
        if protocol == "generateContent":
            headers["x-goog-api-key"] = key
            return (
                f"models/{self.model}:generateContent",
                headers,
                {
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {"maxOutputTokens": self.max_tokens},
                },
            )

        # MiniMax speaks Messages with bearer authentication.
        if self.provider == "anthropic":
            headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
        else:
            headers["Authorization"] = "Bearer " + key
        if protocol == "responses":
            return (
                "responses",
                headers,
                {
                    "model": self.model,
                    "input": prompt,
                    "max_output_tokens": self.max_tokens,
                    "store": False,
                },
            )
        path = "messages" if protocol == "messages" else "chat/completions"
        return (
            path,
            headers,
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": self.max_tokens,
            },
        )

    def _text(self, result):
        protocol = self.endpoint.protocol
        if protocol == "generateContent":
            if result.get("promptFeedback", {}).get("blockReason"):
                raise RuntimeError("Gemini blocked the prompt")
            candidate = result["candidates"][0]
            if candidate.get("finishReason") != "STOP":
                raise RuntimeError("Incomplete or blocked Gemini response")
            return "".join(
                part["text"]
                for part in candidate["content"]["parts"]
                if "text" in part and not part.get("thought")
            )
        if protocol == "responses":
            if result.get("status", "completed") != "completed":
                raise RuntimeError(
                    "Incomplete response. Check model and output token budget."
                )
            return "".join(
                part["text"]
                for item in result["output"]
                if item["type"] == "message"
                for part in item["content"]
                if part["type"] == "output_text"
            )
        if protocol == "messages":
            if result.get("stop_reason") not in (None, "end_turn", "stop_sequence"):
                raise RuntimeError("Incomplete response from the model")
            return "".join(c["text"] for c in result["content"] if c["type"] == "text")
        choice = result["choices"][0]
        if choice.get("finish_reason") in ("length", "content_filter"):
            raise RuntimeError("Incomplete response from the model")
        return choice["message"]["content"]

    def __call__(self, prompt):
        key = _credential(self.provider, self.endpoint.key)
        path, headers, data = self._request(prompt, key)
        url = urlsplit(self.endpoint.url)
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
            text = self._text(result)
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


def _validate_options(model, timeout, max_tokens):
    if (
        not model
        or model.startswith("-")
        or not 1 <= max_tokens <= 16384
        or not 0 < timeout <= 1800
    ):
        raise ValueError(
            "Provide a model, positive timeout and valid output token limit"
        )


def api_agent(provider, model, *, base_url=None, timeout=90, max_tokens=2048):
    _validate_options(model, timeout, max_tokens)
    if provider == "gemini":
        # Unlike the other APIs, Gemini puts the model identifier in the URL.
        model = model.removeprefix("models/")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", model):
            raise ValueError("Expected a Gemini model ID")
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
        endpoint = Endpoint(provider, base_url, "TRINKLE_API_KEY")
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
        with tempfile.TemporaryDirectory(prefix="trinkle-proposal-") as cwd:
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
