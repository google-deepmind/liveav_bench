# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""LLM judge interface and `MockJudge` / `GeminiJudge` implementations.

`Judge` and `MockJudge` use Python stdlib only so offline rating tests and
`--judge=mock` runs require no third-party dependencies. `GeminiJudge` loads
`google-genai` lazily on construction (`liveav_bench[gemini]`), bounds each call
with `asyncio.wait_for`, retries transient API/network/timeout and response
parse errors with fuzzed exponential backoff, and fails fast with
`JudgeConfigError` on configuration, auth, or invalid-model errors.
"""

from __future__ import annotations

import abc
import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
import functools
import json
import logging
import math
import os
import random
import re
import sys
import time
from typing import Any, TypeVar
import urllib.parse

from liveav_bench import schemas
from liveav_bench.autorater import parser
from liveav_bench.autorater import prompts

DEFAULT_JUDGE_MODEL = "gemini-4-hydrogen"
DEFAULT_API_VERSION = "v1beta"
MAX_ATTEMPTS = 5
REQUEST_TIMEOUT_S = 90.0
RETRY_BASE_DELAY_S = 1.0
RETRY_MAX_DELAY_S = 30.0
DEFAULT_MAX_OUTPUT_TOKENS = 8192
DEFAULT_THINKING_BUDGET = 2048
DEFAULT_THINKING_LEVEL = "LOW"

_T = TypeVar("_T")

_NON_RETRYABLE_STATUSES = frozenset({
    "INVALID_ARGUMENT",
    "UNAUTHENTICATED",
    "PERMISSION_DENIED",
    "NOT_FOUND",
    "FAILED_PRECONDITION",
})
_TRANSIENT_HTTP_CODES = frozenset({408, 429})
_KEY_PARAM_RE = re.compile(
    r"([?&](?:key|api_key|token|sig)=)[^&\s'\"]+", re.IGNORECASE
)
_URL_USERINFO_RE = re.compile(r"(https?://)[^/\s@]+@")


def _redact_url(url: str) -> str:
  """Strips userinfo, query parameters, and fragments from `url`."""
  try:
    parsed = urllib.parse.urlsplit(url)
  except ValueError:
    return url
  if not parsed.scheme or not parsed.netloc:
    return url
  host = parsed.hostname or ""
  if ":" in host and not host.startswith("["):
    host = f"[{host}]"
  netloc = f"{host}:{parsed.port}" if parsed.port is not None else host
  return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def _is_gemini_4(model: str) -> bool:
  name = model.removeprefix("models/").lower()
  return name.startswith("gemini-4")


class JudgeError(RuntimeError):  # pylint: disable=g-bad-exception-name
  """Raised when a judge call fails after bounded retries."""


class JudgeConfigError(ValueError):
  """Raised on non-retryable judge configuration, auth, or model errors."""


class Judge(abc.ABC):
  """Abstract interface for LiveAV-Bench LLM autoraters.

  Concurrency contract:
    A single `Judge` instance is safe to share concurrently across multiple
    `asyncio` tasks on one event loop.

  Error & retry contract:
    * `preflight()` synchronously verifies credentials, prompt assets, and model
      access before a batch run (call before starting the `asyncio` event loop
      or wrap via `asyncio.to_thread` from async code). It raises
      `JudgeConfigError` on non-retryable configuration/auth/model errors and
      `JudgeError` on transient connectivity or service failures.
    * `rate_content()`, `rate_guidance()`, `rate_unit()`, and `rate_behavior()`
      validate model outputs strictly via `autorater.parser` and retry
      transient API, network, timeout, and malformed-output parse errors up to
      a bounded attempt limit.
    * Non-retryable configuration, authentication, permission, or
      model-not-found errors raise `JudgeConfigError` immediately without
      retries.
    * Exhausting retries raises `JudgeError`.

  Attributes:
    name: Short backend identifier recorded in `describe()["judge"]`.
  """

  name: str = ""

  def preflight(self) -> None:
    """Synchronously checks configuration and connectivity before a batch run.

    Implementations may perform blocking I/O or sleeps; call `preflight()`
    before starting the `asyncio` event loop or wrap it via `asyncio.to_thread`
    when calling from async code.
    """

  @abc.abstractmethod
  def describe(self) -> dict[str, Any]:
    """Returns JSON-serializable judge settings (never includes `api_key`)."""

  @abc.abstractmethod
  async def rate_content(self, prompt: str) -> dict[str, Any]:
    """Rates a content prompt (`reply`, `call_out`, `narration`)."""

  @abc.abstractmethod
  async def rate_guidance(self, prompt: str) -> dict[str, Any]:
    """Rates one guidance step-boundary prompt (`expectation_guidance.md`)."""

  @abc.abstractmethod
  async def rate_unit(
      self, prompt: str, flags: Sequence[str]
  ) -> dict[str, Any]:
    """Rates one unit prompt (`narration_unit`)."""

  @abc.abstractmethod
  async def rate_behavior(self, payload: Mapping[str, Any]) -> str:
    """Rates one overlap event payload and returns an FDB v1.5 behavior tag."""

  async def aclose(self) -> None:
    """Releases any asynchronous transport resources held by the judge."""


class MockJudge(Judge):
  """Deterministic pure-stdlib judge for `--judge=mock` and unit tests.

  Safe for concurrent `asyncio` tasks on one event loop. Records every prompt
  and behavior payload it receives for test assertions.

  Attributes:
    model: Model name reported by `describe()`.
    content_prompts: Prompts passed to `rate_content`, in call order.
    guidance_prompts: Prompts passed to `rate_guidance`, in call order.
    unit_calls: `(prompt, tuple(flags))` pairs passed to `rate_unit`, in order.
    behavior_payloads: Copied payloads passed to `rate_behavior`, in order.
  """

  name = "mock"

  def __init__(
      self,
      *,
      content_verdict: Mapping[str, Any] | None = None,
      guidance_verdict: Mapping[str, Any] | None = None,
      unit_verdict: Mapping[str, Any] | None = None,
      behavior_tag: str = "C_RESPOND",
      model: str = "mock",
  ):
    """Initializes `MockJudge` with deterministic canned verdicts.

    Args:
      content_verdict: Optional verdict returned by `rate_content`; defaults to
        a score-5 on-time response verdict.
      guidance_verdict: Optional verdict returned by `rate_guidance`; defaults
        to a `correct_next` verdict.
      unit_verdict: Optional overrides merged into `rate_unit` outputs; defaults
        to `False` for every requested flag.
      behavior_tag: Tag in `schemas.FDB_BEHAVIOR_TAGS` returned by
        `rate_behavior`.
      model: Model label recorded in `describe()`.

    Raises:
      JudgeConfigError: If `behavior_tag`, `content_verdict`,
        `guidance_verdict`, or `model` is invalid.
    """
    if not isinstance(model, str) or not model.strip():
      raise JudgeConfigError("model must not be empty.")
    if behavior_tag not in schemas.FDB_BEHAVIOR_TAGS:
      choices = ", ".join(schemas.FDB_BEHAVIOR_TAGS)
      raise JudgeConfigError(
          f"Unknown behavior_tag {behavior_tag!r}; expected one of {choices}."
      )
    base_content: dict[str, Any] = {
        "score": 5,
        "behavior": "C_RESPOND",
        "abstained": False,
        "flagged_on_check_in": False,
        "response_span": "00:01.00-00:02.00",
        "reasoning": "mock verdict",
    }
    if content_verdict is not None:
      try:
        base_content = parser.parse_content_verdict(
            json.dumps(dict(content_verdict), ensure_ascii=False)
        )
      except (TypeError, ValueError) as e:
        raise JudgeConfigError(str(e)) from e
    base_guidance: dict[str, Any] = {
        "span": "00:01.00-00:02.00",
        "verdict": "correct_next",
        "earlier_span": None,
        "reasoning": "mock guidance verdict",
    }
    if guidance_verdict is not None:
      try:
        base_guidance = parser.parse_guidance_verdict(
            json.dumps(dict(guidance_verdict), ensure_ascii=False)
        )
      except (TypeError, ValueError) as e:
        raise JudgeConfigError(str(e)) from e
    resolved_unit: dict[str, Any] = {}
    if unit_verdict is not None:
      resolved_unit = dict(unit_verdict)
      known_flags = set(parser.NARRATION_FLAGS)
      for flag, val in resolved_unit.items():
        if flag in known_flags and not isinstance(val, bool):
          raise JudgeConfigError(
              f"Unit verdict flag {flag!r} must be true or false, got {val!r}."
          )
    self.model = model.strip()
    self._content_verdict = base_content
    self._guidance_verdict = base_guidance
    self._unit_verdict = resolved_unit
    self._behavior_tag = behavior_tag
    self.content_prompts: list[str] = []
    self.guidance_prompts: list[str] = []
    self.unit_calls: list[tuple[str, tuple[str, ...]]] = []
    self.behavior_payloads: list[dict[str, Any]] = []

  def describe(self) -> dict[str, Any]:
    """Returns deterministic metadata for `MockJudge`."""
    return {
        "judge": self.name,
        "model": self.model,
    }

  async def rate_content(self, prompt: str) -> dict[str, Any]:
    """Records `prompt` and returns a copy of the configured content verdict."""
    self.content_prompts.append(prompt)
    return dict(self._content_verdict)

  async def rate_guidance(self, prompt: str) -> dict[str, Any]:
    """Records `prompt` and returns a copy of the guidance verdict."""
    self.guidance_prompts.append(prompt)
    return dict(self._guidance_verdict)

  async def rate_unit(
      self, prompt: str, flags: Sequence[str]
  ) -> dict[str, Any]:
    """Records `(prompt, flags)` and returns boolean flags for `flags`."""
    if not flags:
      raise ValueError("flags must not be empty.")
    flag_tuple = tuple(flags)
    verdict: dict[str, Any] = {flag: False for flag in flag_tuple}
    verdict["reasoning"] = "mock unit verdict"
    verdict.update(self._unit_verdict)
    validated = parser.parse_unit_verdict(
        json.dumps(verdict, ensure_ascii=False), flag_tuple
    )
    self.unit_calls.append((prompt, flag_tuple))
    return validated

  async def rate_behavior(self, payload: Mapping[str, Any]) -> str:
    """Records `payload` and returns the configured FDB v1.5 behavior tag."""
    self.behavior_payloads.append(dict(payload))
    return self._behavior_tag


def _load_genai() -> tuple[Any, Any, Any]:
  """Lazily imports `google.genai`, `errors`, and `types`."""
  try:
    # pylint: disable=g-import-not-at-top
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types as genai_types
    # pylint: enable=g-import-not-at-top
  except ImportError as e:
    raise JudgeConfigError(
        "Gemini judge requires google-genai; install"
        f' "liveav_bench[gemini]" ({e}).'
    ) from e
  return genai, genai_errors, genai_types


def _transport_exception_types() -> tuple[type[BaseException], ...]:
  """Returns already-loaded HTTP transport exception base classes, if any."""
  extra: list[type[BaseException]] = []
  for mod_name, attr in (
      ("httpx", "HTTPError"),
      ("httpx2", "HTTPError"),
      ("aiohttp", "ClientError"),
      ("google.auth.exceptions", "TransportError"),
  ):
    mod = sys.modules.get(mod_name)
    exc_cls = getattr(mod, attr, None) if mod is not None else None
    if isinstance(exc_cls, type) and issubclass(exc_cls, BaseException):
      extra.append(exc_cls)
  return tuple(extra)


def _is_non_retryable_api_error(exc: BaseException, genai_errors: Any) -> bool:
  """Returns True when `exc` is a permanent 4xx/auth/model `APIError`."""
  api_error_cls = (
      getattr(genai_errors, "APIError", None)
      if genai_errors is not None
      else None
  )
  if api_error_cls is None or not isinstance(exc, api_error_cls):
    return False
  code = getattr(exc, "code", None)
  if isinstance(code, int) and not isinstance(code, bool):
    if code in _TRANSIENT_HTTP_CODES or code >= 500:
      return False
    if 400 <= code < 500:
      return True
  status = str(getattr(exc, "status", "") or "").upper()
  return status in _NON_RETRYABLE_STATUSES


def _handled_exceptions(genai_errors: Any) -> tuple[type[BaseException], ...]:
  """Returns exception classes handled by `GeminiJudge` retries/preflight."""
  types_list: list[type[BaseException]] = [
      TimeoutError,
      asyncio.TimeoutError,
      ConnectionError,
      OSError,
      ValueError,
  ]
  api_error_cls = (
      getattr(genai_errors, "APIError", None)
      if genai_errors is not None
      else None
  )
  if isinstance(api_error_cls, type) and issubclass(
      api_error_cls, BaseException
  ):
    types_list.append(api_error_cls)
  types_list.extend(_transport_exception_types())
  return tuple(types_list)


class GeminiJudge(Judge):
  """Gemini Developer API autorater backed by `google-genai`.

  Safe for concurrent `asyncio` tasks sharing one event loop. Never logs or
  serializes `api_key` (omitted from `describe()` and `__repr__()`, and
  redacted from error messages).

  Attributes:
    model: Gemini model identifier used for rating requests.
    base_url: Optional custom API endpoint URL.
  """

  name = "gemini"

  def __init__(
      self,
      model: str = DEFAULT_JUDGE_MODEL,
      *,
      api_key: str | None = None,
      base_url: str | None = None,
      max_attempts: int = MAX_ATTEMPTS,
      timeout_s: float = REQUEST_TIMEOUT_S,
      max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
      thinking_budget: int | None = DEFAULT_THINKING_BUDGET,
      thinking_level: str | None = None,
      client: Any | None = None,
      sleep_fn: Callable[[float], Awaitable[None]] | None = None,
      rng: random.Random | None = None,
  ):
    """Initializes `GeminiJudge` and its underlying `google.genai.Client`.

    Args:
      model: Gemini model id (defaults to `"gemini-4-hydrogen"`).
      api_key: Gemini API key; defaults to `GEMINI_API_KEY` or `GOOGLE_API_KEY`.
      base_url: Optional custom Gemini API base URL. When
        `GOOGLE_GENAI_API_VERSION` is unset, `api_version` defaults to
        `"v1beta"` because external `google-genai>=3.1` defaults to `v1`, which
        rejects `thinking_config` and `system_instruction`.
      max_attempts: Maximum attempts per judge call (`>= 1`).
      timeout_s: Per-attempt `asyncio.wait_for` timeout in seconds (`> 0`).
      max_output_tokens: Maximum response tokens per call (`>= 1`).
      thinking_budget: Maximum thinking tokens per call (`>= 0`, or `None` to
        leave unset).
      thinking_level: Optional thinking level (e.g. `"LOW"`); defaults to
        `DEFAULT_THINKING_LEVEL` on `gemini-4-*` models when `thinking_budget`
        is left at `DEFAULT_THINKING_BUDGET`.
      client: Optional prebuilt `genai.Client`-compatible instance for testing.
      sleep_fn: Optional async sleep callable for deterministic backoff tests.
      rng: Optional `random.Random` instance for deterministic backoff jitter.

    Raises:
      JudgeConfigError: If `google-genai` is missing, `api_key` is missing, or
        any configuration parameter is invalid.
    """
    if not isinstance(model, str) or not model.strip():
      raise JudgeConfigError("model must not be empty.")
    if (
        isinstance(max_attempts, bool)
        or not isinstance(max_attempts, int)
        or max_attempts < 1
    ):
      raise JudgeConfigError(
          f"max_attempts must be a positive integer, got {max_attempts!r}."
      )
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(float(timeout_s))
        or float(timeout_s) <= 0.0
    ):
      raise JudgeConfigError(f"timeout_s must be positive, got {timeout_s!r}.")
    if (
        isinstance(max_output_tokens, bool)
        or not isinstance(max_output_tokens, int)
        or max_output_tokens < 1
    ):
      raise JudgeConfigError(
          "max_output_tokens must be a positive integer, got"
          f" {max_output_tokens!r}."
      )
    if thinking_budget is not None and (
        isinstance(thinking_budget, bool)
        or not isinstance(thinking_budget, int)
        or thinking_budget < 0
    ):
      raise JudgeConfigError(
          "thinking_budget must be a non-negative integer or None, got"
          f" {thinking_budget!r}."
      )
    if thinking_level is not None and (
        not isinstance(thinking_level, str) or not thinking_level.strip()
    ):
      raise JudgeConfigError(
          "thinking_level must be a non-empty string or None, got"
          f" {thinking_level!r}."
      )
    normalized_url: str | None = None
    if base_url is not None:
      if not isinstance(base_url, str) or not base_url.strip():
        raise JudgeConfigError("base_url must not be empty when provided.")
      normalized_url = base_url.strip()

    secret_to_redact = ""
    if client is None:
      genai, genai_errors, genai_types = _load_genai()
      if api_key is not None:
        resolved_key = api_key.strip()
      else:
        resolved_key = (
            os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()
      if not resolved_key:
        raise JudgeConfigError(
            "No Gemini API key: set GEMINI_API_KEY or pass api_key."
        )
      secret_to_redact = resolved_key
      # External google-genai>=3.1 defaults to v1, which rejects
      # thinking_config and system_instruction (developer_instruction).
      api_version: str | None = DEFAULT_API_VERSION
      if (os.environ.get("GOOGLE_GENAI_API_VERSION") or "").strip():
        api_version = None
      http_options = None
      if normalized_url is not None or api_version is not None:
        http_options = genai_types.HttpOptions(
            base_url=normalized_url,
            api_version=api_version,
        )
      self._client = genai.Client(
          api_key=resolved_key, vertexai=False, http_options=http_options
      )
      self._owns_client = True
    else:
      try:
        _, genai_errors, genai_types = _load_genai()
      except JudgeConfigError:
        genai_errors, genai_types = None, None
      if isinstance(api_key, str) and api_key.strip():
        secret_to_redact = api_key.strip()
      self._client = client
      self._owns_client = False

    self.model = model.strip()
    self.base_url = normalized_url
    self._secret_token = secret_to_redact
    self._preflight_done = False
    self._max_attempts = max_attempts
    self._timeout_s = float(timeout_s)
    self._max_output_tokens = max_output_tokens
    if thinking_level is not None:
      self._thinking_level: str | None = thinking_level.strip().upper()
      self._thinking_budget: int | None = None
    elif thinking_budget == DEFAULT_THINKING_BUDGET and _is_gemini_4(
        self.model
    ):
      self._thinking_level = DEFAULT_THINKING_LEVEL
      self._thinking_budget = None
    else:
      self._thinking_level = None
      self._thinking_budget = thinking_budget
    self._genai_errors = genai_errors
    self._genai_types = genai_types
    self._sleep = sleep_fn if sleep_fn is not None else asyncio.sleep
    self._rng = rng if rng is not None else random.Random()

  def _redact(self, message: object) -> str:
    """Scrubs URL credentials, query secrets, and `api_key` from errors."""
    cleaned = _KEY_PARAM_RE.sub(r"\1[REDACTED]", str(message))
    cleaned = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", cleaned)
    if len(self._secret_token) >= 4:
      cleaned = cleaned.replace(self._secret_token, "[REDACTED]")
    return cleaned

  def _format_error(self, exc: BaseException | None) -> str:
    """Formats `exc` with its class name and redacted message."""
    if exc is None:
      return "unknown error"
    detail = self._redact(exc).strip()
    name = type(exc).__name__
    if not detail:
      return name
    if detail.startswith(name):
      return detail
    return f"{name}: {detail}"

  def __repr__(self) -> str:
    redacted_url = (
        _redact_url(self.base_url) if self.base_url is not None else None
    )
    return f"GeminiJudge(model={self.model!r}, base_url={redacted_url!r})"

  def preflight(self) -> None:
    """Synchronously verifies prompts, credentials, and model metadata upfront.

    Runs blocking `models.get` and retry `time.sleep` calls; invoke before
    starting the `asyncio` event loop or wrap via `asyncio.to_thread` when
    called from async code.
    """
    if self._preflight_done:
      return
    for kind in prompts.PROMPT_KINDS:
      _ = prompts.load_prompt(kind)
    handled = _handled_exceptions(self._genai_errors)
    for attempt in range(2):
      try:
        self._client.models.get(model=self.model)
        self._preflight_done = True
        return
      except JudgeConfigError:
        raise
      except handled as exc:
        if _is_non_retryable_api_error(exc, self._genai_errors):
          raise JudgeConfigError(
              "Gemini judge preflight failed with non-retryable error:"
              f" {self._redact(exc)}"
          ) from None
        if attempt == 1:
          raise JudgeError(
              f"Gemini judge preflight failed: {self._redact(exc)}"
          ) from None
        time.sleep(RETRY_BASE_DELAY_S)

  def describe(self) -> dict[str, Any]:
    """Returns non-secret judge configuration for rating records and caches."""
    info: dict[str, Any] = {
        "judge": self.name,
        "model": self.model,
    }
    if self.base_url is not None:
      info["base_url"] = _redact_url(self.base_url)
    return info

  async def aclose(self) -> None:
    """Closes the owned async `google-genai` client, if present."""
    if self._owns_client and hasattr(self._client, "aio"):
      aclose_fn = getattr(self._client.aio, "aclose", None)
      if callable(aclose_fn):
        await aclose_fn()

  def _build_config(self, system_instruction: str | None) -> Any:
    """Constructs per-call generation configuration."""
    if self._genai_types is not None:
      thinking_config = None
      if self._thinking_level is not None:
        thinking_config = self._genai_types.ThinkingConfig(
            thinking_level=self._thinking_level
        )
      elif self._thinking_budget is not None:
        thinking_config = self._genai_types.ThinkingConfig(
            thinking_budget=self._thinking_budget
        )
      return self._genai_types.GenerateContentConfig(
          max_output_tokens=self._max_output_tokens,
          system_instruction=system_instruction,
          thinking_config=thinking_config,
      )
    cfg: dict[str, Any] = {
        "max_output_tokens": self._max_output_tokens,
    }
    if self._thinking_level is not None:
      cfg["thinking_config"] = {"thinking_level": self._thinking_level}
    elif self._thinking_budget is not None:
      cfg["thinking_config"] = {"thinking_budget": self._thinking_budget}
    if system_instruction is not None:
      cfg["system_instruction"] = system_instruction
    return cfg

  async def _call_with_retries(
      self,
      contents: str,
      parse_fn: Callable[[str], _T],
      *,
      system_instruction: str | None = None,
  ) -> _T:
    """Runs `generate_content` with timeout and fuzzed exponential backoff."""
    config = self._build_config(system_instruction)
    handled = _handled_exceptions(self._genai_errors)
    last_error: BaseException | None = None
    for attempt in range(self._max_attempts):
      try:
        response = await asyncio.wait_for(
            self._client.aio.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            ),
            timeout=self._timeout_s,
        )
        raw_text = getattr(response, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
          raise ValueError("Gemini judge returned an empty response.")
        return parse_fn(raw_text)
      except JudgeConfigError:
        raise
      except handled as exc:
        if _is_non_retryable_api_error(exc, self._genai_errors):
          raise JudgeConfigError(
              "Gemini judge failed with non-retryable error:"
              f" {self._redact(exc)}"
          ) from None
        last_error = exc
        if attempt + 1 < self._max_attempts:
          base_delay = min(RETRY_MAX_DELAY_S, RETRY_BASE_DELAY_S * (2**attempt))
          delay = base_delay * (0.5 + self._rng.random())
          logging.warning(
              "Gemini judge attempt %d/%d failed (%s); retrying in %.2fs.",
              attempt + 1,
              self._max_attempts,
              self._format_error(exc),
              delay,
          )
          await self._sleep(delay)
    raise JudgeError(
        f"Gemini judge failed after {self._max_attempts} attempts:"
        f" {self._format_error(last_error)}"
    ) from None

  async def rate_content(self, prompt: str) -> dict[str, Any]:
    """Rates a content prompt and returns a validated verdict dictionary."""
    return await self._call_with_retries(prompt, parser.parse_content_verdict)

  async def rate_guidance(self, prompt: str) -> dict[str, Any]:
    """Rates a guidance step-boundary prompt and returns a validated verdict."""
    return await self._call_with_retries(prompt, parser.parse_guidance_verdict)

  async def rate_unit(
      self, prompt: str, flags: Sequence[str]
  ) -> dict[str, Any]:
    """Rates a unit prompt and returns a validated boolean-flag dictionary."""
    if not flags:
      raise ValueError("flags must not be empty.")
    flag_tuple = tuple(flags)
    return await self._call_with_retries(
        prompt, functools.partial(parser.parse_unit_verdict, flags=flag_tuple)
    )

  async def rate_behavior(self, payload: Mapping[str, Any]) -> str:
    """Rates an overlap event payload using the `"behavior"` instruction."""
    system_instruction = prompts.load_prompt("behavior")
    contents = json.dumps(dict(payload), ensure_ascii=False)
    return await self._call_with_retries(
        contents,
        parser.parse_behavior_tag,
        system_instruction=system_instruction,
    )
