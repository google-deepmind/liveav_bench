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

"""Rollout audio transcription (`events.jsonl` alignment and Gemini ASR).

Produces time-aligned word-level `transcript.json` files for recorded rollouts.
Supports offline alignment directly from `events.jsonl` (`EventsTranscriber`,
pure Python stdlib) as well as audio transcription via the Gemini API
(`GeminiTranscriber`, requiring `liveav_bench[gemini]`).
"""

from __future__ import annotations

import abc
import asyncio
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import json
import math
import os
import re
import sys
import time
from typing import Any, TypeGuard

from liveav_bench import audio_io
from liveav_bench import rollout_io
from liveav_bench import schemas
from liveav_bench import validation

DEFAULT_TRANSCRIBE_MODEL = "gemini-3-flash-preview"
DEFAULT_API_VERSION = "v1beta"
MAX_ATTEMPTS = 5
RETRY_BASE_DELAY_S = 1.0
REQUEST_TIMEOUT_S = 120.0

_NON_RETRYABLE_HTTP_CODES = frozenset({400, 401, 403, 404})
_KEY_PARAM_RE = re.compile(
    r"([?&](?:key|api_key|token|sig)=)[^&\s'\"]+", re.IGNORECASE
)
_URL_USERINFO_RE = re.compile(r"(https?://)[^/\s@]+@")
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)
_THOUGHT_RE = re.compile(r"<thought>.*?</thought>", re.DOTALL)
_WORD_RE = re.compile(r"\S+")

_TRANSCRIBE_PROMPT = (
    "Transcribe all spoken words in this audio with accurate start and end"
    " timestamps in seconds relative to the start of the audio (0.0). Return"
    ' a JSON object with keys "text" (string) and "words" (array of objects'
    ' with "text" string, "start_s" number, and "end_s" number in'
    ' chronological order). If there is no speech, return {"text": "",'
    ' "words": []}.'
)


def _transport_exception_types() -> tuple[type[BaseException], ...]:
  """Returns loaded HTTP transport exception base classes, if any."""
  found: list[type[BaseException]] = []
  for mod_name, attr in (
      ("httpx2", "HTTPError"),
      ("httpx", "HTTPError"),
      ("aiohttp", "ClientError"),
      ("google.auth.exceptions", "TransportError"),
  ):
    mod = sys.modules.get(mod_name)
    cls = getattr(mod, attr, None) if mod is not None else None
    if isinstance(cls, type) and issubclass(cls, BaseException):
      found.append(cls)
  return tuple(found)


def _redact_text(message: object, secret_token: str = "") -> str:
  """Scrubs URL credentials, query secrets, and `secret_token` from text."""
  cleaned = _KEY_PARAM_RE.sub(r"\1[REDACTED]", str(message))
  cleaned = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", cleaned)
  if len(secret_token) >= 4:
    cleaned = cleaned.replace(secret_token, "[REDACTED]")
  return cleaned


class TranscriberConfigError(ValueError):
  """Non-retryable configuration, dependency, or credential error."""


@dataclasses.dataclass(frozen=True)
class TranscribeResult:
  """Outcome of transcribing one rollout folder.

  Immutable and safe to share across threads and `asyncio` tasks.

  Attributes:
    tape_id: Identifier of the rollout's tape.
    status: One of `"completed"`, `"skipped"`, or `"failed"`.
    num_words: Number of words in the resulting or cached transcript.
    error: Exception summary when `status == "failed"`, otherwise `""`.
  """

  tape_id: str
  status: str
  num_words: int = 0
  error: str = ""


class Transcriber(abc.ABC):
  """Abstract interface for rollout audio transcribers.

  Concurrency contract:
    `preflight` is called synchronously before worker tasks start. `transcribe`
    may be awaited concurrently by up to `num_workers` `asyncio` tasks sharing
    one `Transcriber` instance.

  Exception contract:
    * Non-retryable configuration, missing optional dependency, authentication,
      permission, or model-not-found errors should raise
      `TranscriberConfigError` (a `ValueError` subclass) without retrying;
      `transcribe_rollouts` aborts the batch immediately on
      `TranscriberConfigError`.
    * Per-tape missing or corrupt input errors should raise `FileNotFoundError`,
      `validation.FormatError`, or `ValueError` (not `TranscriberConfigError`).
    * Transient transport, timeout, rate-limit, server, or unparseable model
      output errors should be retried internally up to a bounded limit and raise
      `RuntimeError` (or `ConnectionError` / `TimeoutError`) if all attempts
      fail.

  Attributes:
    name: Short identifier of the transcriber backend.
  """

  name: str = ""

  def preflight(self) -> None:
    """Validates configuration and credentials before transcribing rollouts."""

  @abc.abstractmethod
  async def transcribe(
      self, wav_path: str, rollout_dir: str
  ) -> schemas.Transcript:
    """Produces a word-aligned `schemas.Transcript` for one rollout.

    Args:
      wav_path: Path to the rollout's `output.wav`.
      rollout_dir: Path to the rollout directory `<rollouts_dir>/<tape_id>/`.

    Returns:
      Time-aligned `schemas.Transcript`.
    """


def _transcribe_events_sync(
    wav_path: str, rollout_dir: str
) -> schemas.Transcript:
  """Aligns `events.jsonl` against `wav_path` sample rate synchronously."""
  info = audio_io.read_wav_info(wav_path)
  full_duplex = rollout_io.is_full_duplex_rollout(rollout_dir)
  events_path = os.path.join(rollout_dir, schemas.EVENTS_FILENAME)
  has_events = os.path.isfile(events_path)
  if not full_duplex and has_events:
    events = rollout_io.read_events(events_path)
    if rollout_io.has_output_transcript_events(events):
      return rollout_io.transcript_from_events(events, info.sample_rate)
  samples = audio_io.read_pcm16(wav_path)
  if audio_io.dbfs(samples) <= schemas.VOICE_DBFS:
    return schemas.Transcript(text="", words=())
  if full_duplex:
    raise ValueError(
        f"Rollout in {rollout_dir} is continuous full-duplex and omits turn-end"
        " markers; run `liveav_bench transcribe --backend=gemini` instead."
    )
  if has_events:
    raise ValueError(
        f"{schemas.EVENTS_FILENAME} in {rollout_dir} contains no"
        " output_transcript events for non-silent"
        f" {schemas.OUTPUT_AUDIO_FILENAME}."
    )
  raise FileNotFoundError(
      f"Missing {schemas.EVENTS_FILENAME} in {rollout_dir}."
  )


class EventsTranscriber(Transcriber):
  """Pure-stdlib offline transcriber backed by `events.jsonl` and `output.wav`.

  Safe for concurrent use across `asyncio` tasks; disk reads are offloaded via
  `asyncio.to_thread`.
  """

  name = "events"

  async def transcribe(
      self, wav_path: str, rollout_dir: str
  ) -> schemas.Transcript:
    """Builds a transcript from `events.jsonl`, or empty if audio is silent.

    Args:
      wav_path: Path to `output.wav`.
      rollout_dir: Path to `<rollouts_dir>/<tape_id>/`.

    Returns:
      Aligned `schemas.Transcript`.

    Raises:
      FileNotFoundError: If `events.jsonl` is missing and `output.wav` is not
        silent.
      ValueError: If `events.jsonl` exists on non-silent `output.wav` but
        contains no `output_transcript` events.
      validation.FormatError: If `events.jsonl` is malformed.
    """
    return await asyncio.to_thread(
        _transcribe_events_sync, wav_path, rollout_dir
    )


def _import_genai() -> tuple[Any, Any, Any]:
  """Lazily imports `google.genai`, `google.genai.errors`, and `types`."""
  try:
    # pylint: disable=g-import-not-at-top
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types
    # pylint: enable=g-import-not-at-top
  except ImportError as e:
    raise TranscriberConfigError(
        "google-genai is required for Gemini transcription;"
        f' install "liveav_bench[gemini]" ({e}).'
    ) from e
  return genai, genai_errors, types


def _read_voiced_wav_bytes(wav_path: str) -> bytes | None:
  """Returns raw WAV bytes if `wav_path` contains speech above `VOICE_DBFS`."""
  samples = audio_io.read_pcm16(wav_path)
  if audio_io.dbfs(samples) <= schemas.VOICE_DBFS:
    return None
  with open(wav_path, "rb") as f:
    return f.read()


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
  """Returns whether `value` is a finite non-boolean `int` or `float`."""
  return (
      isinstance(value, (int, float))
      and not isinstance(value, bool)
      and math.isfinite(float(value))
  )


def _extract_json_object(raw_text: str) -> dict[str, Any]:
  """Extracts and parses a JSON object from model output text."""
  cleaned = _THOUGHT_RE.sub("", raw_text).strip()
  fence_match = _FENCE_RE.search(cleaned)
  candidate = fence_match.group(1) if fence_match else cleaned
  try:
    parsed = json.loads(candidate)
  except json.JSONDecodeError as exc:
    first = candidate.find("{")
    last = candidate.rfind("}")
    if first == -1 or last <= first:
      raise ValueError(
          "Gemini transcription response did not contain JSON."
      ) from exc
    try:
      parsed = json.loads(candidate[first : last + 1])
    except json.JSONDecodeError as e:
      raise ValueError(
          f"Gemini transcription response was not valid JSON: {e}"
      ) from e
  if not isinstance(parsed, dict):
    raise ValueError("Gemini transcription JSON root must be an object.")
  return parsed


def _parse_transcript_response(raw_text: str) -> schemas.Transcript:
  """Validates and converts Gemini JSON output into a `schemas.Transcript`."""
  data = _extract_json_object(raw_text)
  raw_words = data.get("words")
  if not isinstance(raw_words, list):
    raise ValueError("Gemini transcription JSON missing `words` list.")

  words: list[schemas.Word] = []
  for i, item in enumerate(raw_words):
    if not isinstance(item, Mapping):
      raise ValueError(f"Transcript word {i} must be an object.")
    text = item.get("text")
    start_raw = item.get("start_s")
    end_raw = item.get("end_s")
    if (
        not isinstance(text, str)
        or not _is_finite_number(start_raw)
        or not _is_finite_number(end_raw)
    ):
      raise ValueError(
          f"Transcript word {i} must have string `text` and numeric"
          " `start_s`/`end_s`."
      )
    start_s = float(start_raw)
    end_s = float(end_raw)
    if start_s < 0.0 or start_s > end_s + 0.05:
      raise ValueError(
          f"Transcript word {i} has invalid span [{start_s}, {end_s}]."
      )
    end_s = max(start_s, end_s)
    stripped = text.strip()
    if not stripped:
      continue
    matches = list(_WORD_RE.finditer(stripped))
    if len(matches) == 1:
      words.append(
          schemas.Word(
              text=matches[0].group(0),
              start_s=round(start_s, 4),
              end_s=round(end_s, 4),
          )
      )
    else:
      total_chars = len(stripped)
      span_s = max(0.0, end_s - start_s)
      for match in matches:
        w_start = round(start_s + span_s * (match.start() / total_chars), 4)
        w_end = max(
            w_start, round(start_s + span_s * (match.end() / total_chars), 4)
        )
        words.append(
            schemas.Word(text=match.group(0), start_s=w_start, end_s=w_end)
        )
  return schemas.Transcript.from_words(words)


class GeminiTranscriber(Transcriber):
  """Word-level rollout audio transcriber backed by `google-genai`.

  Skips silent `output.wav` files (`dBFS <= schemas.VOICE_DBFS`) locally with
  zero API calls. Retries transient HTTP 429 / 5xx, network, timeout, and
  malformed-JSON failures up to `max_attempts` times with exponential backoff,
  and fails immediately with `TranscriberConfigError` on non-retryable
  400/401/403/404 client errors.

  Concurrency contract:
    `preflight` validates credentials and model access synchronously before
    workers start. `transcribe` is safe to share across concurrent `asyncio`
    tasks within a single event loop.

  Attributes:
    model: Gemini model id used for transcription.
  """

  name = "gemini"

  def __init__(
      self,
      model: str = DEFAULT_TRANSCRIBE_MODEL,
      *,
      api_key: str | None = None,
      base_url: str | None = None,
      request_timeout_s: float = REQUEST_TIMEOUT_S,
      max_attempts: int = MAX_ATTEMPTS,
      client: Any = None,
  ):
    """Initializes the Gemini audio transcriber.

    Args:
      model: Gemini model id, defaulting to `DEFAULT_TRANSCRIBE_MODEL`.
      api_key: Gemini API key; falls back to `GEMINI_API_KEY` or
        `GOOGLE_API_KEY` environment variables.
      base_url: Optional custom Gemini API endpoint URL. When
        `GOOGLE_GENAI_API_VERSION` is unset, `api_version` defaults to
        `"v1beta"` because external `google-genai>=3.1` defaults to `v1`, which
        lacks `gemini-3-flash-preview` and `json_mode`.
      request_timeout_s: Per-attempt RPC timeout in seconds (must be positive).
      max_attempts: Maximum attempts on transient failures (at least 1).
      client: Optional pre-configured `genai.Client` instance (for testing).

    Raises:
      TranscriberConfigError: If `google-genai` is not installed, `model` is
        empty, `request_timeout_s <= 0`, `max_attempts < 1`, or no API key is
        set when `client` is `None`.
    """
    if not model.strip():
      raise TranscriberConfigError("model must not be empty.")
    if request_timeout_s <= 0:
      raise TranscriberConfigError(
          f"request_timeout_s must be positive, got {request_timeout_s}."
      )
    if max_attempts < 1:
      raise TranscriberConfigError(
          f"max_attempts must be at least 1, got {max_attempts}."
      )
    genai, genai_errors, types = _import_genai()
    if api_key is not None:
      resolved_key = api_key.strip()
    else:
      resolved_key = (os.environ.get("GEMINI_API_KEY") or "").strip() or (
          os.environ.get("GOOGLE_API_KEY") or ""
      ).strip()
    if client is None and not resolved_key:
      raise TranscriberConfigError(
          "No Gemini API key: set GEMINI_API_KEY or pass api_key."
      )
    normalized_url: str | None = None
    if base_url is not None:
      if not isinstance(base_url, str) or not base_url.strip():
        raise TranscriberConfigError(
            "base_url must not be empty when provided."
        )
      normalized_url = base_url.strip()
    self.model = model.strip()
    self._request_timeout_s = float(request_timeout_s)
    self._max_attempts = max_attempts
    self._genai_errors = genai_errors
    self._types = types
    self._secret_token = resolved_key or ""
    self._owns_client = client is None
    self._preflight_done = False
    if client is not None:
      self._client = client
    else:
      http_options: dict[str, str] = {}
      if normalized_url is not None:
        http_options["base_url"] = normalized_url
      # External google-genai>=3.1 defaults to v1, which rejects preview
      # transcription models and response_mime_type="application/json".
      if not (os.environ.get("GOOGLE_GENAI_API_VERSION") or "").strip():
        http_options["api_version"] = DEFAULT_API_VERSION
      self._client = genai.Client(
          api_key=resolved_key,
          vertexai=False,
          http_options=http_options or None,
      )

  def _redact(self, message: object) -> str:
    """Scrubs URL credentials, query secrets, and `api_key` from errors."""
    return _redact_text(message, self._secret_token)

  async def aclose(self) -> None:
    """Closes the owned async `google-genai` client, if present."""
    if self._owns_client and hasattr(self._client, "aio"):
      aclose_fn = getattr(self._client.aio, "aclose", None)
      if callable(aclose_fn):
        await aclose_fn()

  def _is_non_retryable_api_error(self, error: BaseException) -> bool:
    """Returns whether `error` is a permanent 4xx (non-429) client/API error."""
    code = getattr(error, "code", None)
    if code in _NON_RETRYABLE_HTTP_CODES:
      return True
    if isinstance(error, self._genai_errors.ClientError):
      return isinstance(code, int) and code != 429 and 400 <= code < 500
    return False

  def preflight(self) -> None:
    """Verifies Gemini API credentials and model access once before batch work.

    Retries once on transient network, 429, or 5xx errors. Raises
    `TranscriberConfigError` immediately on 400/401/403/404 client errors.

    Raises:
      TranscriberConfigError: If credentials or model access are rejected.
      RuntimeError: If transient preflight errors persist across retry.
    """
    if self._preflight_done:
      return
    last_error: BaseException | None = None
    transport_errors: tuple[type[BaseException], ...] = (
        OSError,
        *_transport_exception_types(),
    )
    for attempt in range(2):
      try:
        self._client.models.get(model=self.model)
        self._preflight_done = True
        return
      except self._genai_errors.APIError as e:
        if self._is_non_retryable_api_error(e):
          code = getattr(e, "code", None)
          raise TranscriberConfigError(
              f"Gemini preflight rejected ({code}): {self._redact(e)}"
          ) from e
        last_error = e
      except transport_errors as e:
        last_error = e
      if attempt == 0:
        time.sleep(RETRY_BASE_DELAY_S)
    raise RuntimeError(
        f"Gemini preflight failed after retry: {self._redact(last_error)}"
    ) from last_error

  async def transcribe(
      self, wav_path: str, rollout_dir: str
  ) -> schemas.Transcript:
    """Transcribes `wav_path` with Gemini, skipping silent audio locally.

    Args:
      wav_path: Path to the rollout's `output.wav`.
      rollout_dir: Path to `<rollouts_dir>/<tape_id>/` (unused).

    Returns:
      Word-aligned `schemas.Transcript`.

    Raises:
      TranscriberConfigError: Immediately on non-retryable 400/401/403/404 API
        errors.
      RuntimeError: If transient API, timeout, or parse failures exhaust all
        `max_attempts` attempts.
    """
    del rollout_dir
    wav_bytes = await asyncio.to_thread(_read_voiced_wav_bytes, wav_path)
    if wav_bytes is None:
      return schemas.Transcript(text="", words=())

    contents = [
        self._types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
        _TRANSCRIBE_PROMPT,
    ]
    config = self._types.GenerateContentConfig(
        response_mime_type="application/json",
    )

    retryable_errors: tuple[type[BaseException], ...] = (
        asyncio.TimeoutError,
        ConnectionError,
        OSError,
        ValueError,
        *_transport_exception_types(),
    )
    last_error: BaseException | None = None
    for attempt in range(1, self._max_attempts + 1):
      try:
        response = await asyncio.wait_for(
            self._client.aio.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            ),
            timeout=self._request_timeout_s,
        )
        raw_text = getattr(response, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
          raise ValueError("Gemini transcription returned empty text.")
        return _parse_transcript_response(raw_text)
      except self._genai_errors.APIError as e:
        if self._is_non_retryable_api_error(e):
          code = getattr(e, "code", None)
          raise TranscriberConfigError(
              f"Gemini transcription request rejected ({code}):"
              f" {self._redact(e)}"
          ) from e
        last_error = e
      except retryable_errors as e:
        last_error = e

      if attempt < self._max_attempts:
        await asyncio.sleep(RETRY_BASE_DELAY_S * (2 ** (attempt - 1)))

    raise RuntimeError(
        f"Gemini transcription failed after {self._max_attempts} attempts:"
        f" {self._redact(last_error)}"
    ) from last_error


def _check_rollout_status_sync(
    rollout_dir: str, skip_existing: bool
) -> tuple[str, int]:
  """Checks on-disk rollout files before transcribing one tape."""
  error_path = os.path.join(rollout_dir, schemas.ERROR_FILENAME)
  wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
  if os.path.lexists(error_path) or not os.path.isfile(wav_path):
    return ("skipped", 0)
  transcript_path = os.path.join(rollout_dir, schemas.TRANSCRIPT_FILENAME)
  if skip_existing and os.path.isfile(transcript_path):
    try:
      cached = rollout_io.read_transcript(transcript_path)
    except (validation.FormatError, OSError):
      return ("run", 0)
    return ("skipped", len(cached.words))
  return ("run", 0)


def _save_transcript_sync(
    transcript_path: str, transcript: schemas.Transcript
) -> None:
  """Validates `transcript` against schema rules and writes it atomically."""
  errors = validation.transcript_errors(transcript.to_dict())
  if errors:
    raise validation.FormatError("; ".join(errors))
  rollout_io.write_transcript(transcript_path, transcript)


async def transcribe_rollouts(
    rollouts_dir: str,
    tape_ids: Sequence[str],
    transcriber: Transcriber,
    *,
    num_workers: int = 1,
    skip_existing: bool = False,
    on_done: Callable[[TranscribeResult], Any] | None = None,
) -> list[TranscribeResult]:
  """Transcribes rollout folders under `rollouts_dir` concurrently.

  Skips rollouts with `error.json` or missing `output.wav` cleanly. When
  `skip_existing=True`, validates existing `transcript.json` via
  `validation.transcript_errors` and re-transcribes if corrupt. All blocking
  filesystem reads and atomic writes run via `asyncio.to_thread` inside the
  per-tape exception handler so single-tape errors are recorded as
  `TranscribeResult(..., status="failed")` while fatal
  `TranscriberConfigError`s abort the run immediately.

  Args:
    rollouts_dir: Directory containing `<tape_id>/` rollout folders.
    tape_ids: Ordered sequence of unique tape ids to process.
    transcriber: `Transcriber` implementation to run.
    num_workers: Maximum concurrent worker tasks (at least 1).
    skip_existing: If `True`, skip rollouts with a valid existing
      `transcript.json`.
    on_done: Optional callback invoked with each `TranscribeResult` as its task
      finishes.

  Returns:
    List of `TranscribeResult` objects in the same order as `tape_ids`.

  Raises:
    ValueError: If `num_workers < 1` or `tape_ids` contains duplicates.
    TranscriberConfigError: If `transcriber.preflight()` or a worker raises a
      fatal configuration/credential error.
  """
  if num_workers < 1:
    raise ValueError(f"num_workers must be at least 1, got {num_workers}.")
  if len(set(tape_ids)) != len(tape_ids):
    raise ValueError("tape_ids must be unique.")

  await asyncio.to_thread(transcriber.preflight)
  semaphore = asyncio.Semaphore(num_workers)
  aborted = False

  async def _process_one(tape_id: str) -> TranscribeResult:
    nonlocal aborted
    rollout_dir = os.path.join(rollouts_dir, tape_id)
    wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
    transcript_path = os.path.join(rollout_dir, schemas.TRANSCRIPT_FILENAME)
    try:
      async with semaphore:
        if aborted:
          raise asyncio.CancelledError()
        try:
          action, cached_words = await asyncio.to_thread(
              _check_rollout_status_sync, rollout_dir, skip_existing
          )
          if action == "skipped":
            result = TranscribeResult(
                tape_id=tape_id, status="skipped", num_words=cached_words
            )
          else:
            if aborted:
              raise asyncio.CancelledError()
            transcript = await transcriber.transcribe(wav_path, rollout_dir)
            await asyncio.to_thread(
                _save_transcript_sync, transcript_path, transcript
            )
            result = TranscribeResult(
                tape_id=tape_id,
                status="completed",
                num_words=len(transcript.words),
            )
        except TranscriberConfigError:
          aborted = True
          raise
    except TranscriberConfigError:
      raise
    except Exception as e:  # pylint: disable=broad-exception-caught
      result = TranscribeResult(
          tape_id=tape_id,
          status="failed",
          error=_redact_text(f"{type(e).__name__}: {e}"),
      )
    if on_done is not None:
      on_done(result)
    return result

  tasks = [asyncio.create_task(_process_one(tid)) for tid in tape_ids]
  try:
    return list(await asyncio.gather(*tasks))
  except BaseException:
    aborted = True
    for task in tasks:
      if not task.done():
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    raise
