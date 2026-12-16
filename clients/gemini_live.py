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

"""Gemini Live API client (`google-genai`).

Streams audio and video frames over the Live API WebSocket and maps server
messages to `ServerEvent`s, translating transient API and WebSocket transport
failures to `ConnectionError` so `inference` can retry dropped tapes cleanly.
Defaults follow what a long audio-visual tape needs:

*   Audio responses with input and output transcription.
*   Context window compression (a sliding window), because audio+video
    sessions are otherwise limited to about 2 minutes.
*   Session resumption, so planned `go_away` rotations resume the same
    conversation instead of starting a new one.
*   Otherwise the API's defaults (voice activity detection, interruptions),
    so the model is measured as shipped.

Needs `pip install "liveav_bench[gemini]"` and a Gemini API key in
`GEMINI_API_KEY` (or `GOOGLE_API_KEY`).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
import contextlib
import os
from typing import Any, cast
from urllib import parse as urllib_parse

from google import genai
from google.genai import errors as genai_errors
from google.genai import live as genai_live
from google.genai import types
from websockets import exceptions as ws_exceptions

from liveav_bench.clients import base

DEFAULT_MODEL = "gemini-3.8-live"
DEFAULT_API_VERSION = "v1beta"
OUTPUT_SAMPLE_RATE = 24000
THINKING_LEVELS = ("minimal", "low", "medium", "high")
TURN_COVERAGES = (
    "turn_includes_only_activity",
    "turn_includes_all_input",
    "turn_includes_audio_activity_and_all_video",
)

_NORMAL_CLOSE_CODE = 1000
_PCM_MIME_TYPES = frozenset({"audio/pcm", "audio/l16"})
_TRANSIENT_CODES = frozenset({
    429,
    _NORMAL_CLOSE_CODE,
    1001,
    1005,
    1006,
    1011,
    1012,
    1013,
    1014,
})


def _is_expected_pcm(mime_type: str | None) -> bool:
  """Returns whether `mime_type` is 24 kHz PCM audio (or raises on mismatch)."""
  if not mime_type:
    return True
  media_type, *params = (part.strip().lower() for part in mime_type.split(";"))
  if not media_type.startswith("audio/"):
    return False
  if media_type not in _PCM_MIME_TYPES:
    raise ValueError(
        f"Unsupported audio MIME type {mime_type!r}; expected audio/pcm."
    )
  for param in params:
    key, _, value = param.partition("=")
    if key.strip() == "rate":
      try:
        rate = int(value)
      except ValueError as e:
        raise ValueError(
            f"Invalid audio sample rate in MIME type {mime_type!r}."
        ) from e
      if rate != OUTPUT_SAMPLE_RATE:
        raise ValueError(
            f"Unsupported audio sample rate {rate} Hz in {mime_type!r};"
            f" expected {OUTPUT_SAMPLE_RATE} Hz."
        )
  return True


@contextlib.contextmanager
def _translate_errors() -> Iterator[None]:
  """Maps transient `google-genai` and WebSocket failures to `ConnectionError`."""
  try:
    yield
  except genai_errors.APIError as e:
    if isinstance(e, genai_errors.ServerError) or e.code in _TRANSIENT_CODES:
      raise ConnectionError(str(e)) from e
    raise
  except ws_exceptions.ConnectionClosed as e:
    if e.rcvd is not None and e.rcvd.code not in _TRANSIENT_CODES:
      raise
    raise ConnectionError(str(e)) from e
  except ws_exceptions.InvalidStatus as e:
    status = e.response.status_code
    if status == 429 or status >= 500:
      raise ConnectionError(str(e)) from e
    raise


_MODALITY_SUFFIX: Mapping[types.MediaModality, str] = {
    types.MediaModality.MODALITY_UNSPECIFIED: "text",
    types.MediaModality.TEXT: "text",
    types.MediaModality.AUDIO: "audio",
    types.MediaModality.IMAGE: "image",
    types.MediaModality.VIDEO: "video",
}
_INPUT_MODALITIES = frozenset({"text", "audio", "image", "video"})
_OUTPUT_MODALITIES = frozenset({"text", "audio"})


def _nonneg_int(value: Any) -> int | None:
  if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
    return value
  return None


def _add_modality_counts(
    out: dict[str, Any],
    prefix: str,
    details: Sequence[types.ModalityTokenCount] | None,
    allowed: frozenset[str],
) -> None:
  """Aggregates modality counts into `out` under `<prefix>_<mod>_tokens`."""
  if not details:
    return
  totals: dict[str, int] = {}
  for entry in details:
    count = _nonneg_int(entry.token_count)
    if count is None or entry.modality is None:
      continue
    suffix = _MODALITY_SUFFIX.get(entry.modality)
    if suffix is None or suffix not in allowed:
      continue
    totals[suffix] = totals.get(suffix, 0) + count
  for suffix, total in totals.items():
    out[f"{prefix}_{suffix}_tokens"] = total


def _usage_from_metadata(
    usage: types.UsageMetadata, *, model: str | None = None
) -> dict[str, Any]:
  """Converts Gemini `UsageMetadata` to the flat `usage` event payload.

  Gemini Live reports `thoughts_token_count` separately from
  `response_token_count` (and `total_token_count`). Because the canonical
  `usage` schema defines `output_tokens` as including reasoning tokens,
  `thoughts_token_count` is folded into `output_tokens` (and into
  `total_tokens` when `total_token_count == prompt + response`).

  Args:
    usage: Raw `UsageMetadata` attached to a `LiveServerMessage`.
    model: Optional model identifier to include in the payload.

  Returns:
    Flat dictionary of non-negative token counts, or `{}` if none are present.
  """
  counts: dict[str, Any] = {}
  prompt_tokens = _nonneg_int(usage.prompt_token_count)
  response_tokens = _nonneg_int(usage.response_token_count)
  cached_tokens = _nonneg_int(usage.cached_content_token_count)
  total_tokens = _nonneg_int(usage.total_token_count)
  thoughts_tokens = _nonneg_int(usage.thoughts_token_count)

  if prompt_tokens is not None:
    counts["input_tokens"] = prompt_tokens
  if response_tokens is not None or thoughts_tokens is not None:
    counts["output_tokens"] = (response_tokens or 0) + (thoughts_tokens or 0)
  if cached_tokens is not None:
    counts["cached_input_tokens"] = cached_tokens
  if total_tokens is not None:
    resp_tokens = response_tokens or 0
    if (
        thoughts_tokens is not None
        and thoughts_tokens > 0
        and prompt_tokens is not None
        and total_tokens == prompt_tokens + resp_tokens
    ):
      counts["total_tokens"] = total_tokens + thoughts_tokens
    else:
      counts["total_tokens"] = total_tokens
  if thoughts_tokens is not None:
    counts["output_reasoning_tokens"] = thoughts_tokens

  _add_modality_counts(
      counts, "input", usage.prompt_tokens_details, _INPUT_MODALITIES
  )
  _add_modality_counts(
      counts, "cached_input", usage.cache_tokens_details, _INPUT_MODALITIES
  )
  _add_modality_counts(
      counts, "output", usage.response_tokens_details, _OUTPUT_MODALITIES
  )
  if not counts:
    return {}
  result: dict[str, Any] = {"provider": "gemini", "cumulative": False}
  if model:
    result["model"] = model
  result.update(counts)
  return result


def events_from_message(
    message: types.LiveServerMessage,
    *,
    model: str | None = None,
) -> Iterator[base.ServerEvent]:
  """Yields the `ServerEvent`s in one Live API server message, in order.

  Args:
    message: Raw message received from the `google-genai` Live API.
    model: Optional model id attached to emitted `usage` events.

  Yields:
    Translated `ServerEvent` items in wire order (`usage` before
    `turn_complete` so `go_away` rotations do not drop final-turn usage).

  Raises:
    ValueError: If an `audio/*` inline blob is not PCM at `OUTPUT_SAMPLE_RATE`.
  """
  if message.session_resumption_update is not None:
    update = message.session_resumption_update
    if update.resumable and update.new_handle:
      yield base.ServerEvent(base.RESUMPTION_HANDLE, text=update.new_handle)
  content = message.server_content
  if content is not None:
    if content.input_transcription and content.input_transcription.text:
      yield base.ServerEvent(
          base.INPUT_TRANSCRIPT, text=content.input_transcription.text
      )
    if content.output_transcription and content.output_transcription.text:
      yield base.ServerEvent(
          base.OUTPUT_TRANSCRIPT, text=content.output_transcription.text
      )
    if content.model_turn and content.model_turn.parts:
      for part in content.model_turn.parts:
        blob = part.inline_data
        if blob and blob.data and _is_expected_pcm(blob.mime_type):
          yield base.ServerEvent(base.AUDIO, audio=blob.data)
  if message.usage_metadata is not None:
    usage = _usage_from_metadata(message.usage_metadata, model=model)
    if usage:
      yield base.ServerEvent(base.USAGE, data=usage)
  if content is not None and content.interrupted:
    yield base.ServerEvent(base.INTERRUPTED)
  if content is not None and content.turn_complete:
    yield base.ServerEvent(base.TURN_COMPLETE)
  if message.go_away is not None:
    yield base.ServerEvent(base.GO_AWAY)


class _GeminiSession(base.LiveSession):
  """Wraps a `google-genai` live session."""

  def __init__(self, session: genai_live.AsyncSession, *, model: str = ""):
    self._session = session
    self._model = model or None

  async def send_audio(self, pcm: bytes, sample_rate: int) -> None:
    with _translate_errors():
      await self._session.send_realtime_input(
          audio=types.Blob(data=pcm, mime_type=f"audio/pcm;rate={sample_rate}")
      )

  async def send_frame(self, jpeg: bytes) -> None:
    with _translate_errors():
      await self._session.send_realtime_input(
          video=types.Blob(data=jpeg, mime_type="image/jpeg")
      )

  async def end_audio(self) -> None:
    with _translate_errors():
      await self._session.send_realtime_input(audio_stream_end=True)

  async def receive(self) -> AsyncIterator[base.ServerEvent]:
    # `session.receive()` ends after each turn, so keep reading until the
    # connection closes.
    with _translate_errors():
      while True:
        got_message = False
        try:
          async for message in self._session.receive():
            got_message = True
            for event in events_from_message(message, model=self._model):
              yield event
        except genai_errors.APIError as e:
          if e.code == _NORMAL_CLOSE_CODE:
            return
          raise
        if not got_message:
          return


def _redact_url(url: str) -> str:
  """Returns `url` without query parameters, fragments, or userinfo."""
  parsed = urllib_parse.urlsplit(url)
  host = parsed.hostname or ""
  if ":" in host and not host.startswith("["):
    host = f"[{host}]"
  try:
    port = parsed.port
  except ValueError:
    port = None
  netloc = f"{host}:{port}" if port is not None else host
  return urllib_parse.urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def _extract_base_url(
    http_options: types.HttpOptionsOrDict | None,
) -> str | None:
  """Extracts a redacted `base_url` from `http_options`, if configured."""
  if http_options is None:
    return None
  raw = (
      http_options.get("base_url")
      if isinstance(http_options, Mapping)
      else getattr(http_options, "base_url", None)
  )
  if isinstance(raw, str) and raw.strip():
    return _redact_url(raw.strip())
  return None


def _with_default_api_version(
    http_options: types.HttpOptionsOrDict | None,
) -> types.HttpOptionsOrDict:
  """Defaults `http_options.api_version` to `v1beta` without mutating input."""
  if http_options is None:
    return {"api_version": DEFAULT_API_VERSION}
  if isinstance(http_options, Mapping):
    if http_options.get("api_version"):
      return http_options
    return cast(
        types.HttpOptionsDict,
        {**http_options, "api_version": DEFAULT_API_VERSION},
    )
  if http_options.api_version:
    return http_options
  return http_options.model_copy(update={"api_version": DEFAULT_API_VERSION})


class GeminiLiveClient(base.LiveClient):
  """Streams tapes to a Gemini Live model.

  Attributes:
    model: Live model id passed to the Gemini Live API.
  """

  name = "gemini_live"
  output_sample_rate = OUTPUT_SAMPLE_RATE

  def __init__(
      self,
      model: str = DEFAULT_MODEL,
      *,
      api_key: str | None = None,
      system_instruction: str | None = None,
      thinking_level: str | None = None,
      proactive_video: bool = False,
      turn_coverage: str | None = None,
      http_options: types.HttpOptionsOrDict | None = None,
  ):
    """Initializes the client.

    Args:
      model: Live model id, e.g. `"gemini-3.8-live"`.
      api_key: Gemini API key; defaults to `GEMINI_API_KEY` or `GOOGLE_API_KEY`.
      system_instruction: Optional system instruction.
      thinking_level: Optional thinking level for models that support it
        (`"minimal"`, `"low"`, `"medium"`, `"high"`, case-insensitive); None
        keeps the model default.
      proactive_video: When True, enables `proactive_audio` and
        `proactive_video` in the session `proactivity` config.
      turn_coverage: Optional realtime input turn coverage mode
        (`"turn_includes_only_activity"`, `"turn_includes_all_input"`, or
        `"turn_includes_audio_activity_and_all_video"`, case-insensitive); None
        keeps the API default.
      http_options: Passed to `genai.Client`, e.g. a different `base_url`.
        Defaults `api_version` to `"v1beta"` when unset because the Live API is
        not served on `v1`.

    Raises:
      ValueError: If `model`, `thinking_level`, or `turn_coverage` is invalid,
        or no API key is configured.
    """
    if not model.strip():
      raise ValueError("model must not be empty.")
    normalized_level: str | None = None
    if thinking_level is not None:
      normalized_level = thinking_level.strip().lower()
      if normalized_level not in THINKING_LEVELS:
        choices = ", ".join(THINKING_LEVELS)
        raise ValueError(
            f"Unknown thinking_level {thinking_level!r}; expected one of"
            f" {choices}."
        )
    normalized_coverage: str | None = None
    if turn_coverage is not None:
      normalized_coverage = turn_coverage.strip().lower()
      if normalized_coverage not in TURN_COVERAGES:
        choices = ", ".join(TURN_COVERAGES)
        raise ValueError(
            f"Unknown turn_coverage {turn_coverage!r}; expected one of"
            f" {choices}."
        )
    if api_key is not None:
      api_key = api_key.strip()
    else:
      api_key = (os.environ.get("GEMINI_API_KEY") or "").strip() or (
          os.environ.get("GOOGLE_API_KEY") or ""
      ).strip()
    if not api_key:
      raise ValueError("No Gemini API key: set GEMINI_API_KEY or pass api_key.")
    self.model = model
    self._system_instruction = system_instruction or None
    self._thinking_level = normalized_level
    self._proactive_video = bool(proactive_video)
    self._turn_coverage = normalized_coverage
    self._base_url = _extract_base_url(http_options)
    self._client = genai.Client(
        api_key=api_key,
        vertexai=False,
        http_options=_with_default_api_version(http_options),
    )

  def live_config(self, resume_handle: str | None) -> types.LiveConnectConfig:
    """Returns the session config (public so it can be inspected and tested)."""
    config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        context_window_compression=types.ContextWindowCompressionConfig(
            sliding_window=types.SlidingWindow()
        ),
        session_resumption=types.SessionResumptionConfig(handle=resume_handle),
    )
    if self._system_instruction is not None:
      config.system_instruction = types.Content(
          parts=[types.Part(text=self._system_instruction)]
      )
    if self._thinking_level is not None:
      config.thinking_config = types.ThinkingConfig(
          thinking_level=types.ThinkingLevel(self._thinking_level)
      )
    if self._proactive_video:
      config.proactivity = types.ProactivityConfig(
          proactive_audio=True, proactive_video=True
      )
    if self._turn_coverage is not None:
      config.realtime_input_config = types.RealtimeInputConfig(
          turn_coverage=types.TurnCoverage(self._turn_coverage.upper())
      )
    return config

  @contextlib.asynccontextmanager
  async def connect(
      self, resume_handle: str | None = None
  ) -> AsyncIterator[base.LiveSession]:
    with _translate_errors():
      async with self._client.aio.live.connect(
          model=self.model, config=self.live_config(resume_handle)
      ) as session:
        yield _GeminiSession(session, model=self.model)

  def describe(self) -> Mapping[str, Any]:
    out: dict[str, Any] = {
        "client": self.name,
        "model": self.model,
        "system_instruction": self._system_instruction,
        "thinking_level": self._thinking_level,
        "context_window_compression": "sliding_window",
        "session_resumption": True,
    }
    if self._proactive_video:
      out["proactive_video"] = True
    if self._turn_coverage is not None:
      out["turn_coverage"] = self._turn_coverage
    if self._base_url is not None:
      out["base_url"] = self._base_url
    return out
