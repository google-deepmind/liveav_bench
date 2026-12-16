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

"""Gemini Live Interactions API WebSocket client.

Streams 16 kHz mono 16-bit PCM audio (`input.audio.append`) and 1 fps JPEG
video frames (`input.video.append`) over `v1beta/interactions/live` for models
served through the Live Interactions API (such as `gemini-live-duplex-1`).

Defaults match continuous full-duplex WebSocket sessions:

*   Sets `store = false` on `interaction.create`, as required for unstored live
    interactions.
*   Keeps streaming silent zero-PCM keepalive chunks during `schemas.TAIL_S`
    and omits `input.audio.stop` so the model keeps advancing on late replies.
*   Drops sub-`-60.0 dBFS` idle output comfort noise before emitting `AUDIO`
    events so continuous silence does not ratchet the recorder playback cursor.
*   Reuses the returned `interaction_id` as the `RESUMPTION_HANDLE` and
    reconnects with `interaction.connect` when the server sends
    `interaction.requires_reconnection`.
*   Sends `interaction.complete` and waits briefly for `interaction.completed`
    on normal exit (falling back to `interaction.cancel` on timeout or error,
    or `interaction.disconnect` when detaching with a handle for reconnection).

Needs `websockets>=13.0` (included in `liveav_bench[gemini]` and
`liveav_bench[realtime]`) and a Gemini API key in `GEMINI_API_KEY` (or
`GOOGLE_API_KEY`; optional when `base_url` targets a loopback relay).
"""

from __future__ import annotations

import array
import asyncio
import base64
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
import contextlib
import json
import math
import os
import sys
import time
from typing import Any

from websockets import exceptions as ws_exceptions
from websockets.asyncio import client as ws_client

from liveav_bench import audio_io
from liveav_bench import schemas
from liveav_bench.clients import _realtime_utils
from liveav_bench.clients import base

DEFAULT_MODEL = "gemini-live-duplex-1"
DEFAULT_BASE_URL = (
    "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
)
INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
DEFAULT_SILENCE_DBFS_GATE = schemas.VOICE_DBFS  # -60.0 dBFS.
SETUP_TIMEOUT_S = 20.0
THINKING_LEVELS = ("minimal", "low", "medium", "high")

_CLOSE_TIMEOUT_S = 3.0
_PCM_MIME_TYPES = frozenset({"audio/pcm", "audio/l16"})
# Allowlist matching Interactions API transient error codes so unknown or
# permanent codes (e.g. `authentication`, `payment_required`, `safety`) fail
# fast as `RuntimeError` instead of triggering full-tape retries.
_TRANSIENT_ERROR_CODES = frozenset({
    "aborted",
    "api_error",
    "deadline_exceeded",
    "internal",
    "rate_limit_exceeded",
    "resource_exhausted",
    "service_unavailable",
    "too_many_requests",
    "unavailable",
})
_ALREADY_CONNECTED_CODES = frozenset({"failed_precondition", "invalid_request"})
_CANCELLED_EVENTS = frozenset({"interaction.canceled", "interaction.cancelled"})
_TERMINAL_EVENTS = frozenset({"interaction.completed", *_CANCELLED_EVENTS})
_TERMINAL_ERROR_STATUSES = frozenset({
    "canceled",
    "cancelled",
    "error",
    "failed",
    "incomplete",
})
_MODALITY_SUFFIX: Mapping[str, str] = {
    "TEXT": "text",
    "AUDIO": "audio",
    "IMAGE": "image",
    "VIDEO": "video",
}
_INPUT_MODALITIES = frozenset({"text", "audio", "image", "video"})
_OUTPUT_MODALITIES = frozenset({"text", "audio"})
_DURATION_USAGE_FIELDS = (
    "total_audio_seconds",
    "total_audio_video_seconds",
    "total_standby_seconds",
)
_CLOSE_ERRORS = (
    OSError,
    ws_exceptions.WebSocketException,
    asyncio.TimeoutError,
)


def _normalize_model(model: str) -> str:
  return model if model.startswith("models/") else f"models/{model}"


def _is_expected_pcm(mime_type: Any) -> bool:
  """Returns whether `mime_type` is 24 kHz PCM audio (or raises on mismatch)."""
  if mime_type is None:
    return True
  if not isinstance(mime_type, str):
    raise ValueError(
        f"Audio MIME type must be a string, got {type(mime_type).__name__}."
    )
  if not mime_type.strip():
    return False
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


def _is_audible(pcm: bytes, silence_dbfs_gate: float | None) -> bool:
  """Returns whether 16-bit mono `pcm` passes the comfort-noise gate."""
  if not pcm:
    return False
  if silence_dbfs_gate is None:
    return True
  samples: array.array[int] = array.array("h")
  samples.frombytes(pcm)
  if sys.byteorder == "big":
    samples.byteswap()
  return audio_io.dbfs(samples) >= silence_dbfs_gate


def _decode_json_frame(raw: Any) -> Mapping[str, Any] | None:
  """Decodes one WebSocket frame into a JSON object, or `None` if non-object."""
  if isinstance(raw, (bytes, bytearray)):
    try:
      text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
      raise ValueError(f"Invalid UTF-8 WebSocket frame: {e}") from e
  elif isinstance(raw, str):
    text = raw
  else:
    return None
  try:
    payload = json.loads(text)
  except json.JSONDecodeError as e:
    raise ValueError(f"Invalid JSON WebSocket frame: {e}") from e
  return payload if isinstance(payload, Mapping) else None


def _iter_frame_events(
    payload: Mapping[str, Any],
) -> Iterator[Mapping[str, Any]]:
  """Yields single or batched (`{"events": [...]}`) server events in order."""
  events = payload.get("events")
  if isinstance(events, list):
    for item in events:
      if isinstance(item, Mapping):
        yield item
    return
  yield payload


def _extract_interaction_id(event: Mapping[str, Any]) -> str | None:
  """Extracts a non-empty interaction id from an `interaction.created` event."""
  for key in ("interaction_id", "id"):
    val = event.get(key)
    if isinstance(val, str) and val.strip():
      return val.strip()
  nested = event.get("interaction")
  if isinstance(nested, Mapping):
    val = nested.get("id")
    if isinstance(val, str) and val.strip():
      return val.strip()
  return None


def _maybe_raise_server_error(
    payload: Mapping[str, Any], *, allow_already_connected_retry: bool = False
) -> None:
  """Raises `ConnectionError` on transient API errors, `RuntimeError` else."""
  error = payload.get("error")
  err_map = error if isinstance(error, Mapping) else {}
  code = str(err_map.get("code") or payload.get("code") or "").strip().lower()
  message = str(err_map.get("message") or error or payload)
  label = code or "unknown"
  if code in _TRANSIENT_ERROR_CODES or (
      allow_already_connected_retry
      and code in _ALREADY_CONNECTED_CODES
      and "already connected" in message.lower()
  ):
    raise ConnectionError(
        f"Gemini Live Interactions transient error ({label}): {message}"
    )
  raise RuntimeError(f"Gemini Live Interactions error ({label}): {message}")


def _usage_from_interaction(
    usage: Mapping[str, Any],
    *,
    model: str | None = None,
    cumulative: bool = True,
) -> dict[str, Any]:
  """Converts a Live Interactions usage mapping to flat `events.jsonl` keys."""
  counts: dict[str, Any] = {}
  prompt_tokens = _realtime_utils.nonneg_int(usage.get("total_input_tokens"))
  response_tokens = _realtime_utils.nonneg_int(usage.get("total_output_tokens"))
  cached_tokens = _realtime_utils.nonneg_int(usage.get("total_cached_tokens"))
  total_tokens = _realtime_utils.nonneg_int(usage.get("total_tokens"))
  thought_tokens = _realtime_utils.nonneg_int(usage.get("total_thought_tokens"))

  if prompt_tokens is not None:
    counts["input_tokens"] = prompt_tokens
  if response_tokens is not None or thought_tokens is not None:
    counts["output_tokens"] = (response_tokens or 0) + (thought_tokens or 0)
  if cached_tokens is not None:
    counts["cached_input_tokens"] = cached_tokens
  if total_tokens is not None:
    if (
        thought_tokens
        and prompt_tokens is not None
        and total_tokens == prompt_tokens + (response_tokens or 0)
    ):
      counts["total_tokens"] = total_tokens + thought_tokens
    else:
      counts["total_tokens"] = total_tokens
  if thought_tokens is not None:
    counts["output_reasoning_tokens"] = thought_tokens

  for prefix, key, allowed in (
      ("input", "input_tokens_by_modality", _INPUT_MODALITIES),
      ("cached_input", "cached_tokens_by_modality", _INPUT_MODALITIES),
      ("output", "output_tokens_by_modality", _OUTPUT_MODALITIES),
  ):
    details = usage.get(key)
    if not isinstance(details, list):
      continue
    totals: dict[str, int] = {}
    for entry in details:
      if not isinstance(entry, Mapping):
        continue
      suffix = _MODALITY_SUFFIX.get(str(entry.get("modality") or "").upper())
      tok = _realtime_utils.nonneg_int(entry.get("tokens"))
      if suffix is not None and suffix in allowed and tok is not None:
        totals[suffix] = totals.get(suffix, 0) + tok
    for suffix, total in totals.items():
      counts[f"{prefix}_{suffix}_tokens"] = total

  for field in _DURATION_USAGE_FIELDS:
    seconds = _realtime_utils.nonneg_int(usage.get(field))
    if seconds is not None:
      counts[field] = seconds

  if not counts:
    return {}
  result: dict[str, Any] = {"provider": "gemini", "cumulative": cumulative}
  if model:
    result["model"] = model
  result.update(counts)
  return result


async def _send_best_effort(
    ws: Any, event_type: str, timeout_s: float, lock: asyncio.Lock | None = None
) -> None:
  """Sends one lifecycle control event within `timeout_s`, ignoring errors."""
  if timeout_s <= 0:
    return
  payload = json.dumps({"event_type": event_type})

  async def _write() -> None:
    if lock is not None:
      async with lock:
        await ws.send(payload)
    else:
      await ws.send(payload)

  try:
    await asyncio.wait_for(_write(), timeout=timeout_s)
  except _CLOSE_ERRORS:
    pass


async def _drain_until_terminal(ws: Any, timeout_s: float) -> bool:
  """Reads frames until a terminal interaction event arrives or timeout."""
  deadline = time.monotonic() + timeout_s
  while True:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
      return False
    try:
      raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
    except ws_exceptions.ConnectionClosed:
      return True
    except _CLOSE_ERRORS:
      return False
    try:
      payload = _decode_json_frame(raw)
    except ValueError:
      return False
    if payload is None:
      continue
    for event in _iter_frame_events(payload):
      if str(event.get("event_type") or "") in _TERMINAL_EVENTS:
        return True


class _GeminiInteractionsSession(base.LiveSession):
  """Wraps one open Gemini Live Interactions WebSocket connection."""

  def __init__(
      self,
      ws: Any,
      *,
      model: str,
      silence_dbfs_gate: float | None,
      send_audio_stop: bool,
      interaction_id: str | None = None,
      initial_events: Sequence[Mapping[str, Any]] = (),
      transcript_sources: dict[str, str] | None = None,
  ):
    self._ws = ws
    self._model = model
    self._silence_dbfs_gate = silence_dbfs_gate
    self._send_audio_stop = send_audio_stop
    self._interaction_id = interaction_id
    self._initial_events = list(initial_events)
    self._transcript_sources = (
        transcript_sources if transcript_sources is not None else {}
    )
    self._send_lock = asyncio.Lock()
    self.reconnection_requested = False
    self.terminal = False

  async def _send_json(self, payload: Mapping[str, Any]) -> None:
    with _realtime_utils.translate_ws_errors():
      await self._ws.send(json.dumps(payload))

  async def send_audio(self, pcm: bytes, sample_rate: int) -> None:
    resampled = _realtime_utils.resample_pcm16(
        pcm, sample_rate, INPUT_SAMPLE_RATE
    )
    if not resampled:
      return
    encoded = base64.b64encode(resampled).decode("ascii")
    async with self._send_lock:
      await self._send_json({
          "event_type": "input.audio.append",
          "data": encoded,
      })

  async def send_frame(self, jpeg: bytes) -> None:
    if not jpeg:
      return
    encoded = base64.b64encode(jpeg).decode("ascii")
    async with self._send_lock:
      await self._send_json({
          "event_type": "input.video.append",
          "mime_type": "image/jpeg",
          "data": encoded,
      })

  async def end_audio(self) -> None:
    if not self._send_audio_stop:
      return
    async with self._send_lock:
      await self._send_json({"event_type": "input.audio.stop"})

  def _usage_event(
      self, usage: Any, *, cumulative: bool
  ) -> base.ServerEvent | None:
    if not isinstance(usage, Mapping):
      return None
    data = _usage_from_interaction(
        usage, model=self._model, cumulative=cumulative
    )
    return base.ServerEvent(base.USAGE, data=data) if data else None

  def _handle_event(
      self, event: Mapping[str, Any]
  ) -> Iterator[base.ServerEvent]:
    """Yields `ServerEvent`s for one server event (before raising on errors)."""
    event_type = str(event.get("event_type") or "")
    if event_type == "error":
      _maybe_raise_server_error(event)
      return
    if event_type == "output.audio.start":
      mime_type = event.get("mime_type")
      if not _is_expected_pcm(mime_type):
        raise ValueError(
            f"Unsupported audio MIME type {mime_type!r}; expected audio/pcm."
        )
      return
    if event_type == "output.audio.append":
      if not _is_expected_pcm(event.get("mime_type")):
        return
      data = event.get("data")
      if isinstance(data, str) and data:
        pcm = _realtime_utils.decode_pcm16_base64(data)
        if _is_audible(pcm, self._silence_dbfs_gate):
          yield base.ServerEvent(base.AUDIO, audio=pcm)
      return
    if event_type == "output.transcript.start":
      tid = str(event.get("transcript_id") or "").strip()
      source = str(event.get("source") or "").strip().lower()
      if tid and source:
        self._transcript_sources[tid] = source
      return
    if event_type == "output.transcript.delta":
      tid = str(event.get("transcript_id") or "").strip()
      inline_source = str(event.get("source") or "").strip().lower()
      source = self._transcript_sources.get(tid) or inline_source
      tr_type = str(event.get("transcription_type") or "").strip().lower()
      text = event.get("text")
      if isinstance(text, str) and text and tr_type in ("", "final"):
        if source == "user":
          yield base.ServerEvent(base.INPUT_TRANSCRIPT, text=text)
        elif source == "model":
          yield base.ServerEvent(base.OUTPUT_TRANSCRIPT, text=text)
      return
    if event_type == "output.transcript.stop":
      tid = str(event.get("transcript_id") or "").strip()
      self._transcript_sources.pop(tid, None)
      return
    if event_type == "output.interrupted":
      yield base.ServerEvent(base.INTERRUPTED)
      return
    if event_type == "usage_update":
      usage_ev = self._usage_event(event, cumulative=False)
      if usage_ev is not None:
        yield usage_ev
      return
    if event_type == "interaction.requires_reconnection":
      self.reconnection_requested = True
      yield base.ServerEvent(base.GO_AWAY)
      return
    if event_type == "interaction.completed":
      self.terminal = True
      usage_ev = self._usage_event(event.get("usage"), cumulative=True)
      if usage_ev is not None:
        yield usage_ev
      status = str(event.get("status") or "").strip().lower()
      if status in _TERMINAL_ERROR_STATUSES:
        raise RuntimeError(
            f"Gemini Live Interactions ended with status {status!r}."
        )
      return
    if event_type in _CANCELLED_EVENTS:
      self.terminal = True
      usage_ev = self._usage_event(event.get("usage"), cumulative=True)
      if usage_ev is not None:
        yield usage_ev
      raise RuntimeError("Gemini Live Interactions session cancelled.")
    if event_type == "interaction.status_update":
      usage_ev = self._usage_event(event.get("usage"), cumulative=True)
      if usage_ev is not None:
        yield usage_ev
      status = str(event.get("status") or "").strip().lower()
      if status in _TERMINAL_ERROR_STATUSES:
        self.terminal = True
        raise RuntimeError(
            f"Gemini Live Interactions ended with status {status!r}."
        )
      if status == "idle" and self._send_audio_stop:
        yield base.ServerEvent(base.TURN_COMPLETE)

  async def receive(self) -> AsyncIterator[base.ServerEvent]:
    if self._interaction_id:
      yield base.ServerEvent(base.RESUMPTION_HANDLE, text=self._interaction_id)
    for event in self._initial_events:
      for out in self._handle_event(event):
        yield out
      if self.terminal or self.reconnection_requested:
        return
    self._initial_events.clear()
    async for payload in _realtime_utils.iter_json_messages(self._ws):
      for event in _iter_frame_events(payload):
        for out in self._handle_event(event):
          yield out
        if self.terminal or self.reconnection_requested:
          return

  async def close_interaction(self, *, abort: bool = False) -> None:
    """Completes, cancels, or detaches the server interaction on exit."""
    if self.terminal:
      return
    if self.reconnection_requested and self._interaction_id:
      await _send_best_effort(
          self._ws, "interaction.disconnect", _CLOSE_TIMEOUT_S, self._send_lock
      )
      return
    if abort:
      await _send_best_effort(
          self._ws, "interaction.cancel", _CLOSE_TIMEOUT_S, self._send_lock
      )
      return
    deadline = time.monotonic() + _CLOSE_TIMEOUT_S
    await _send_best_effort(
        self._ws,
        "interaction.complete",
        deadline - time.monotonic(),
        self._send_lock,
    )
    if not await _drain_until_terminal(self._ws, deadline - time.monotonic()):
      await _send_best_effort(
          self._ws, "interaction.cancel", _CLOSE_TIMEOUT_S, self._send_lock
      )


async def _await_handshake(
    ws: Any,
    expected_event: str,
    deadline: float,
    *,
    allow_already_connected_retry: bool = False,
) -> tuple[str | None, list[Mapping[str, Any]]]:
  """Waits for `expected_event` and returns `(id, trailing_events)`."""
  with _realtime_utils.translate_ws_errors():
    while True:
      remaining = deadline - time.monotonic()
      if remaining <= 0:
        raise asyncio.TimeoutError(f"Timed out waiting for {expected_event}.")
      raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
      payload = _decode_json_frame(raw)
      if payload is None:
        continue
      events = list(_iter_frame_events(payload))
      for idx, event in enumerate(events):
        event_type = str(event.get("event_type") or "")
        if event_type == "error":
          _maybe_raise_server_error(
              event,
              allow_already_connected_retry=allow_already_connected_retry,
          )
        if event_type in _CANCELLED_EVENTS:
          raise RuntimeError("Gemini Live Interactions session cancelled.")
        if event_type == "interaction.completed":
          raise ConnectionError(
              f"Session completed before {expected_event} was received."
          )
        if event_type == "interaction.status_update":
          status = str(event.get("status") or "").strip().lower()
          if status in _TERMINAL_ERROR_STATUSES:
            raise RuntimeError(
                f"Gemini Live Interactions ended with status {status!r}."
            )
        if event_type == expected_event:
          return _extract_interaction_id(event), events[idx + 1 :]


class GeminiInteractionsClient(base.LiveClient):
  """Streams tapes over the Gemini Live Interactions API WebSocket.

  Attributes:
    model: Model id passed to `interaction.create`.
  """

  name = "gemini_interactions"
  output_sample_rate = OUTPUT_SAMPLE_RATE
  supports_video = True
  stream_tail_silence = True

  def __init__(
      self,
      model: str = DEFAULT_MODEL,
      *,
      api_key: str | None = None,
      base_url: str | None = None,
      system_instruction: str | None = None,
      thinking_level: str | None = None,
      voice: str | None = None,
      full_duplex: bool = True,
      silence_dbfs_gate: float | None = DEFAULT_SILENCE_DBFS_GATE,
      setup_timeout_s: float = SETUP_TIMEOUT_S,
      connect_fn: Callable[..., Any] | None = None,
  ):
    """Initializes the client.

    Args:
      model: Model id, e.g. `"gemini-live-duplex-1"`.
      api_key: Gemini API key; defaults to `GEMINI_API_KEY` or `GOOGLE_API_KEY`.
        May be omitted when `base_url` targets a loopback relay.
      base_url: WebSocket endpoint URL; defaults to `DEFAULT_BASE_URL`.
      system_instruction: Optional system instruction string.
      thinking_level: Optional thinking level (`"minimal"`, `"low"`, `"medium"`,
        `"high"`, case-insensitive); `None` keeps the model default. Note that
        `gemini-live-duplex-1` rejects `"minimal"`.
      voice: Optional output voice name; `None` keeps the model default.
      full_duplex: When True, keeps streaming zero-PCM keepalive chunks across
        `schemas.TAIL_S` and skips `input.audio.stop` (required for continuous
        full-duplex models). When False, sends `input.audio.stop` on `end_audio`
        and emits `TURN_COMPLETE` on `interaction.status_update` `idle`.
      silence_dbfs_gate: RMS floor in dBFS below which output audio chunks are
        dropped (default `-60.0`); `None` disables gating.
      setup_timeout_s: Seconds to wait for the WebSocket open and handshake
        (`interaction.created` or `interaction.connected`).
      connect_fn: Optional async WebSocket connect callable for tests.

    Raises:
      ValueError: If any argument is invalid or no API key is configured for a
        non-loopback endpoint.
    """
    cleaned_model = model.strip()
    if not cleaned_model or not cleaned_model.removeprefix("models/").strip():
      raise ValueError("model must not be empty.")
    normalized_level: str | None = None
    if thinking_level is not None:
      normalized_level = thinking_level.strip().lower()
      if normalized_level not in THINKING_LEVELS:
        raise ValueError(
            f"Unknown thinking_level {thinking_level!r}; expected one of"
            f" {', '.join(THINKING_LEVELS)}."
        )
    if silence_dbfs_gate is not None and (
        isinstance(silence_dbfs_gate, bool)
        or not isinstance(silence_dbfs_gate, (int, float))
        or not math.isfinite(silence_dbfs_gate)
    ):
      raise ValueError(
          "silence_dbfs_gate must be a finite number or None, got"
          f" {silence_dbfs_gate!r}."
      )
    if (
        isinstance(setup_timeout_s, bool)
        or not isinstance(setup_timeout_s, (int, float))
        or not math.isfinite(setup_timeout_s)
        or setup_timeout_s <= 0
    ):
      raise ValueError(
          f"setup_timeout_s must be positive and finite, got {setup_timeout_s}."
      )
    raw_base = base_url if base_url is not None else DEFAULT_BASE_URL
    self._base_url = _realtime_utils.validate_ws_url(raw_base)
    if api_key is not None:
      raw_key = api_key.strip()
    else:
      raw_key = (os.environ.get("GEMINI_API_KEY") or "").strip() or (
          os.environ.get("GOOGLE_API_KEY") or ""
      ).strip()
    self._api_key = raw_key or None
    if self._api_key is None and not _realtime_utils.is_loopback_ws_url(
        self._base_url
    ):
      raise ValueError("No Gemini API key: set GEMINI_API_KEY or pass api_key.")
    self.model = cleaned_model
    self._system_instruction = system_instruction or None
    self._thinking_level = normalized_level
    self._voice = voice.strip() if voice and voice.strip() else None
    self._full_duplex = bool(full_duplex)
    self.stream_tail_silence = self._full_duplex
    self._silence_dbfs_gate = (
        float(silence_dbfs_gate) if silence_dbfs_gate is not None else None
    )
    self._setup_timeout_s = float(setup_timeout_s)
    self._connect_fn = (
        connect_fn if connect_fn is not None else ws_client.connect
    )
    self._transcript_sources: dict[str, str] = {}

  def request_headers(self) -> dict[str, str]:
    """Returns WebSocket handshake headers."""
    if self._api_key is None:
      return {}
    return {"x-goog-api-key": self._api_key}

  def create_payload(self) -> dict[str, Any]:
    """Returns the initial `interaction.create` event payload."""
    payload: dict[str, Any] = {
        "event_type": "interaction.create",
        "model": _normalize_model(self.model),
        "store": False,
    }
    if self._system_instruction is not None:
      payload["system_instruction"] = self._system_instruction
    generation_config: dict[str, Any] = {}
    if self._thinking_level is not None:
      generation_config["thinking_level"] = self._thinking_level
    if self._voice is not None:
      generation_config["speech_config"] = [{"voice": self._voice}]
    if generation_config:
      payload["generation_config"] = generation_config
    return payload

  def connect_payload(self, interaction_id: str) -> dict[str, Any]:
    """Returns the `interaction.connect` payload for reconnecting."""
    return {"event_type": "interaction.connect", "id": interaction_id}

  @contextlib.asynccontextmanager
  async def connect(
      self, resume_handle: str | None = None
  ) -> AsyncIterator[base.LiveSession]:
    cleaned_handle: str | None = None
    if resume_handle is not None:
      cleaned_handle = resume_handle.strip()
      if not cleaned_handle:
        raise ValueError("resume_handle must not be empty when provided.")
    else:
      self._transcript_sources.clear()

    deadline = time.monotonic() + self._setup_timeout_s
    with _realtime_utils.translate_ws_errors():
      async with self._connect_fn(
          self._base_url,
          additional_headers=self.request_headers(),
          max_size=_realtime_utils.MAX_WS_MESSAGE_BYTES,
          open_timeout=self._setup_timeout_s,
      ) as ws:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
          raise asyncio.TimeoutError("Timed out during WebSocket handshake.")
        if cleaned_handle is not None:
          await asyncio.wait_for(
              ws.send(json.dumps(self.connect_payload(cleaned_handle))),
              timeout=remaining,
          )
          _, initial_events = await _await_handshake(
              ws,
              "interaction.connected",
              deadline,
              allow_already_connected_retry=True,
          )
          interaction_id: str | None = cleaned_handle
        else:
          await asyncio.wait_for(
              ws.send(json.dumps(self.create_payload())),
              timeout=remaining,
          )
          try:
            interaction_id, initial_events = await _await_handshake(
                ws, "interaction.created", deadline
            )
          except (asyncio.TimeoutError, asyncio.CancelledError):
            await _send_best_effort(ws, "interaction.cancel", _CLOSE_TIMEOUT_S)
            raise
        session = _GeminiInteractionsSession(
            ws,
            model=self.model,
            silence_dbfs_gate=self._silence_dbfs_gate,
            send_audio_stop=not self._full_duplex,
            interaction_id=interaction_id,
            initial_events=initial_events,
            transcript_sources=self._transcript_sources,
        )
        aborted = False
        try:
          yield session
        except BaseException:
          aborted = True
          raise
        finally:
          await session.close_interaction(abort=aborted)

  def describe(self) -> Mapping[str, Any]:
    info: dict[str, Any] = {
        "client": self.name,
        "model": self.model,
        "base_url": _realtime_utils.redact_ws_url(self._base_url),
        "system_instruction": self._system_instruction,
        "thinking_level": self._thinking_level,
        "full_duplex": self._full_duplex,
        "silence_dbfs_gate": self._silence_dbfs_gate,
    }
    if self._voice is not None:
      info["voice"] = self._voice
    return info
