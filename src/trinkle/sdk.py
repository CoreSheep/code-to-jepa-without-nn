"""One stateless policy proposal per round via an optional agent SDK."""

import asyncio
import logging
import math
import re
import tempfile
from asyncio import sleep
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from importlib.util import find_spec
from random import SystemRandom
from time import time

from .agents import PROVIDERS, _credential, _validate_options

SDKS = {
    "openai-sdk": ("openai", "agents"),
    "claude-sdk": ("anthropic", "claude_agent_sdk"),
}
_ROLE = (
    "Propose a policy revision from the supplied data. Return only the requested code."
)


DEFAULT_RETRIES = 2
_LOG = logging.getLogger(__name__)
_JITTER = SystemRandom()
_TRANSIENT = {408, 409, 429, 500, 502, 503, 504, 529}


def _status(exc):
    status = getattr(exc, "status_code", None) or getattr(exc, "api_error_status", None)
    return status if isinstance(status, int) else None


def _retry_after(headers):
    for header, divisor in (("retry-after-ms", 1000), ("retry-after", 1)):
        value = headers.get(header)
        if value is None:
            continue
        try:
            delay = float(value) / divisor
        except ValueError:
            if header != "retry-after":
                continue
            try:
                delay = parsedate_to_datetime(value).timestamp() - time()
            except (TypeError, ValueError, OverflowError):
                continue
        if math.isfinite(delay) and delay >= 0:
            return delay
    return None


def _transient(exc):
    status = _status(exc)
    if status is not None:
        quota_errors = ("insufficient_quota", "billing_hard_limit_reached")
        if any(getattr(exc, field, None) in quota_errors for field in ("code", "type")):
            return False
        return status in _TRANSIENT
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    # The Claude CLI reports transport failures without an HTTP status.
    return getattr(exc, "terminal_reason", None) == "api_error" and bool(
        re.search(
            r"\b(ECONNREFUSED|ECONNRESET|ETIMEDOUT|EAI_AGAIN|timed out|connection error)\b",
            getattr(exc, "result", None) or "",
            re.IGNORECASE,
        )
    )


def _retry_delay(exc, attempt):
    if not _transient(exc):
        return None
    headers = getattr(getattr(exc, "response", None), "headers", {})
    if headers.get("x-should-retry") == "false":
        return None
    delay = _retry_after(headers)
    if delay is not None:
        # Never retry earlier than requested or block the run on a long cooldown.
        return delay if delay <= 60 else None
    return _JITTER.uniform(0.5, 1.0) * 2**attempt


@dataclass(frozen=True)
class SDKAgent:
    name: str
    model: str
    timeout: float
    max_tokens: int
    retries: int = DEFAULT_RETRIES

    def __post_init__(self):
        if type(self.retries) is not int or not 0 <= self.retries <= 5:
            raise ValueError("Expected retries to be an integer from 0 to 5")

    @property
    def label(self):
        return f"{self.name}/{self.model}"

    def __call__(self, prompt, *, on_retry=None):
        provider, _ = SDKS[self.name]
        key = _credential(provider, PROVIDERS[provider].key)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "Run synchronous optimize() in a worker via asyncio.to_thread"
            )
        try:
            text = asyncio.run(self._request(prompt, key, on_retry))
        except TimeoutError:
            raise RuntimeError(f"{self.name} timed out") from None
        except Exception as exc:  # noqa: BLE001
            # SDK exceptions can contain HTTP headers, prompts or raw responses.
            status = _status(exc)
            detail = f"HTTP {status}" if status else type(exc).__name__
            if (
                self.name == "claude-sdk"
                and status == 400
                and "credit balance" in f"{exc} {getattr(exc, 'result', '')}".lower()
            ):
                raise RuntimeError(
                    "claude-sdk failed (HTTP 400). Check your Anthropic API credit balance."
                ) from None
            raise RuntimeError(
                f"{self.name} failed ({detail}). Check the SDK, model and provider access."
            ) from None
        if not isinstance(text, str) or not text.strip() or key in text:
            raise RuntimeError(f"{self.name} returned no usable policy")
        return text.strip()

    async def _request(self, prompt, key, on_retry=None):
        # Keep retries inside the proposal boundary, before policy evaluation.
        for attempt in range(self.retries + 1):
            try:
                return await self._propose(prompt, key)
            except Exception as exc:
                if attempt == self.retries:
                    raise
                delay = _retry_delay(exc, attempt)
                if delay is None:
                    raise
                _LOG.warning(
                    "%s retry %d/%d in %.2fs (%s)",
                    self.name,
                    attempt + 1,
                    self.retries,
                    delay,
                    _status(exc) or type(exc).__name__,
                )
            await sleep(delay)
            if on_retry is not None:
                on_retry()

    async def _propose(self, prompt, key):
        async with asyncio.timeout(self.timeout):
            if self.name == "openai-sdk":
                return await self._openai(prompt, key)
            return await self._claude(prompt, key)

    async def _openai(self, prompt, key):
        from agents import Agent, ModelSettings, OpenAIResponsesModel, RunConfig, Runner
        from openai import APIConnectionError, APITimeoutError, AsyncOpenAI

        async with AsyncOpenAI(
            api_key=key,
            base_url=PROVIDERS["openai"].url,
            timeout=self.timeout,
            max_retries=0,
        ) as client:
            agent = Agent(
                name="Trinkle",
                instructions=_ROLE,
                model=OpenAIResponsesModel(model=self.model, openai_client=client),
                model_settings=ModelSettings(max_tokens=self.max_tokens, store=False),
                tools=[],
            )
            try:
                result = await Runner.run(
                    agent,
                    prompt,
                    max_turns=1,
                    run_config=RunConfig(
                        tracing_disabled=True, trace_include_sensitive_data=False
                    ),
                )
            except APITimeoutError:
                raise TimeoutError from None
            except APIConnectionError:
                raise ConnectionError from None
            return result.final_output

    async def _claude(self, prompt, key):
        from claude_agent_sdk import (
            ClaudeAgentOptions,
            ResultError,
            ResultMessage,
            query,
        )

        with tempfile.TemporaryDirectory(prefix="trinkle-claude-") as cwd:
            options = ClaudeAgentOptions(
                model=self.model,
                system_prompt=(
                    _ROLE
                    + " Write a single small edit. For JSON, return exactly one object "
                    'with expression strings as values, e.g. {"output_name":"expression"}. '
                    "For Python, return the whole module. No prose or Markdown."
                ),
                cwd=cwd,
                max_turns=1,
                tools=[],
                setting_sources=[],
                strict_mcp_config=True,
                permission_mode="dontAsk",
                extra_args={"no-session-persistence": None},
                env={
                    "ANTHROPIC_API_KEY": key,
                    "ANTHROPIC_AUTH_TOKEN": "",
                    "ANTHROPIC_BASE_URL": "https://api.anthropic.com",
                    "CLAUDE_CODE_USE_BEDROCK": "0",
                    "CLAUDE_CODE_USE_VERTEX": "0",
                    "CLAUDE_CODE_USE_FOUNDRY": "0",
                    "CLAUDE_CONFIG_DIR": cwd,
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                    "CLAUDE_CODE_MAX_RETRIES": "0",
                    "CLAUDE_CODE_RETRY_WATCHDOG": "0",
                    "CLAUDE_CODE_DISABLE_REPLAYED_THINKING_PROBE": "1",
                    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(self.max_tokens),
                },
            )
            # Drain the stream so the bundled CLI can exit before removing its cwd.
            result = None
            async for message in query(prompt=prompt, options=options):
                if isinstance(message, ResultMessage):
                    result = message
            if result is None:
                return None
            if result.is_error:
                raise ResultError(
                    "Claude request failed",
                    {
                        "api_error_status": result.api_error_status,
                        "terminal_reason": result.terminal_reason,
                        "result": result.result,
                    },
                )
            if result.subtype == "success" and result.stop_reason in (
                None,
                "end_turn",
                "stop_sequence",
            ):
                return result.result
            return None


def sdk_agent(name, model, *, timeout=120, max_tokens=2048, retries=DEFAULT_RETRIES):
    """Build a synchronous proposer for trinkle.optimize without retaining API keys."""
    if name not in SDKS:
        raise ValueError(f"Unknown SDK. Choose from {', '.join(SDKS)}")
    _validate_options(model, timeout, max_tokens)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:@/-]*", model):
        raise ValueError("Invalid SDK model ID")
    agent = SDKAgent(name, model, timeout, max_tokens, retries)
    provider, module = SDKS[name]
    if find_spec(module) is None:
        raise ValueError(f"Missing SDK. Install the '{name}' extra for Trinkle.")
    _credential(provider, PROVIDERS[provider].key)
    return agent
