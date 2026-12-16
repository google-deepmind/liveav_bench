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

"""OpenAI Realtime API (GA WebSocket) live client.

Streams 24 kHz mono 16-bit PCM audio (resampled from 16 kHz input chunks) via
`input_audio_buffer.append` and 1 fps JPEG video frames as
`conversation.item.create` `input_image` message items. Uses the GA Realtime
protocol (`session.type = "realtime"`, no `OpenAI-Beta: realtime=v1` header),
keeps the provider's default server VAD turn detection (never calls
`response.create`), enables user input transcription by default so input WER is
scored alongside Gemini Live, and optionally deletes older image items beyond
`max_image_history` with `conversation.item.delete` when a cap is configured.

Needs `pip install "liveav_bench[realtime]"` (or `websockets>=13.0`) and an API
key in `OPENAI_API_KEY` (optional when `base_url` targets a loopback relay).
"""

from __future__ import annotations

import asyncio
import base64
import collections
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
import contextlib
import json
import logging
import math
import os
from typing import Any

from websockets.asyncio import client as ws_client

from liveav_bench.clients import _realtime_utils
from liveav_bench.clients import base

DEFAULT_MODEL = "gpt-realtime-2.1"
DEFAULT_BASE_URL = "wss://api.openai.com/v1/realtime"
INPUT_SAMPLE_RATE = 24000
OUTPUT_SAMPLE_RATE = 24000
# Keep all video frames by default so comparisons with Gemini Live do not
# artificially clip visual history (OpenAI GA uses server-side auto truncation
# if the 128k context limit is reached). Callers can still set an explicit cap
# via `max_image_history` / `--max_image_history`.
DEFAULT_MAX_IMAGE_HISTORY: int | None = None
DEFAULT_INPUT_TRANSCRIPTION_MODEL = "gpt-4o-mini-transcribe"
IMAGE_DETAILS = ("auto", "low", "high")

resample_pcm16 = _realtime_utils.resample_pcm16

_AUDIO_DELTA_TYPES = frozenset({
    "response.output_audio.delta",
    "response.audio.delta",
})
_OUTPUT_TRANSCRIPT_DELTA_TYPES = frozenset({
    "response.output_audio_transcript.delta",
    "response.audio_transcript.delta",
})
_BENIGN_ERROR_CODES = frozenset({
    "conversation_already_has_active_response",
    "input_audio_buffer_commit_empty",
    "item_delete_invalid",
    "response_cancel_not_active",
})
_TRANSIENT_ERROR_CODES = frozenset({
    "insufficient_capacity",
    "overloaded",
    "rate_limit_exceeded",
    "server_error",
    "service_unavailable",
    "session_expired",
    "timeout",
})
_TRANSIENT_ERROR_TYPES = frozenset({
    "rate_limit_error",
    "server_error",
    "service_unavailable",
})


def _maybe_raise_server_error(error: Any) -> None:
  """Raises `ConnectionError` on transient errors, else `RuntimeError`."""
  if not isinstance(error, Mapping):
    raise RuntimeError(f"OpenAI Realtime error: {error!r}")
  code = str(error.get("code") or "")
  err_type = str(error.get("type") or "")
  message = str(error.get("message") or error)
  if code in _BENIGN_ERROR_CODES:
    logging.debug("Ignoring benign OpenAI Realtime error %s: %s", code, message)
    return
  label = code or err_type or "unknown"
  if code in _TRANSIENT_ERROR_CODES or err_type in _TRANSIENT_ERROR_TYPES:
    raise ConnectionError(
        f"OpenAI Realtime transient error ({label}): {message}"
    )
  raise RuntimeError(f"OpenAI Realtime error ({label}): {message}")


def events_from_payload(
    payload: Mapping[str, Any],
    *,
    model: str | None = None,
) -> Iterator[base.ServerEvent]:
  """Yields `ServerEvent`s translated from one OpenAI Realtime JSON event.

  Args:
    payload: Decoded JSON object sent by the server.
    model: Optional model identifier attached to emitted `usage` events.

  Yields:
    Translated `ServerEvent` objects in wire order (`usage` before
    `turn_complete` so rotations do not drop final-turn token counts).

  Raises:
    ConnectionError: On transient server error events or failed responses.
    RuntimeError: On fatal server error events or failed responses.
    ValueError: If an audio delta is not valid even-length base64 PCM.
  """
  event_type = payload.get("type")
  if event_type in _AUDIO_DELTA_TYPES:
    delta = payload.get("delta")
    if isinstance(delta, str) and delta:
      pcm = _realtime_utils.decode_pcm16_base64(delta)
      if pcm:
        yield base.ServerEvent(base.AUDIO, audio=pcm)
  elif event_type in _OUTPUT_TRANSCRIPT_DELTA_TYPES:
    delta = payload.get("delta")
    if isinstance(delta, str) and delta:
      yield base.ServerEvent(base.OUTPUT_TRANSCRIPT, text=delta)
  elif event_type == "conversation.item.input_audio_transcription.completed":
    transcript = payload.get("transcript")
    if isinstance(transcript, str) and transcript:
      yield base.ServerEvent(base.INPUT_TRANSCRIPT, text=transcript)
  elif event_type == "input_audio_buffer.speech_started":
    yield base.ServerEvent(base.INTERRUPTED)
  elif event_type == "response.done":
    response = payload.get("response")
    if isinstance(response, Mapping):
      usage = response.get("usage")
      raw_id = response.get("id")
      response_id = raw_id if isinstance(raw_id, str) and raw_id else None
      if isinstance(usage, Mapping):
        usage_data = _realtime_utils.parse_openai_style_usage(
            usage,
            provider="openai",
            model=model,
            response_id=response_id,
            cumulative=False,
        )
        if usage_data:
          yield base.ServerEvent(base.USAGE, data=usage_data)
      if response.get("status") == "failed":
        details = response.get("status_details")
        err = details.get("error") if isinstance(details, Mapping) else details
        _maybe_raise_server_error(err)
    yield base.ServerEvent(base.TURN_COMPLETE)
  elif event_type == "error":
    _maybe_raise_server_error(payload.get("error"))


class _OpenAISession(base.LiveSession):
  """Wraps one open OpenAI Realtime WebSocket connection."""

  def __init__(
      self,
      ws: Any,
      *,
      model: str,
      max_image_history: int | None,
      image_detail: str | None = None,
  ):
    self._ws = ws
    self._model = model
    self._max_image_history = max_image_history
    self._image_detail = image_detail
    self._image_item_ids: collections.deque[str] = collections.deque()
    self._next_image_index = 0
    self._send_lock = asyncio.Lock()

  async def _send_json(self, payload: Mapping[str, Any]) -> None:
    with _realtime_utils.translate_ws_errors():
      await self._ws.send(json.dumps(payload))

  async def send_audio(self, pcm: bytes, sample_rate: int) -> None:
    resampled = resample_pcm16(pcm, sample_rate, INPUT_SAMPLE_RATE)
    if not resampled:
      return
    encoded = base64.b64encode(resampled).decode("ascii")
    async with self._send_lock:
      await self._send_json({
          "type": "input_audio_buffer.append",
          "audio": encoded,
      })

  async def send_frame(self, jpeg: bytes) -> None:
    if not jpeg:
      return
    encoded = base64.b64encode(jpeg).decode("ascii")
    async with self._send_lock:
      self._next_image_index += 1
      # OpenAI Realtime item IDs must be <= 32 characters.
      item_id = f"img_{self._next_image_index:06d}"
      content_item: dict[str, Any] = {
          "type": "input_image",
          "image_url": f"data:image/jpeg;base64,{encoded}",
      }
      if self._image_detail is not None:
        content_item["detail"] = self._image_detail
      await self._send_json({
          "type": "conversation.item.create",
          "item": {
              "id": item_id,
              "type": "message",
              "role": "user",
              "content": [content_item],
          },
      })
      self._image_item_ids.append(item_id)
      while (
          self._max_image_history is not None
          and len(self._image_item_ids) > self._max_image_history
      ):
        oldest_id = self._image_item_ids.popleft()
        await self._send_json({
            "type": "conversation.item.delete",
            "item_id": oldest_id,
        })

  async def end_audio(self) -> None:
    # Provider-default server VAD commits user turns automatically; never force
    # a turn with `response.create` or `input_audio_buffer.commit`.
    return None

  async def receive(self) -> AsyncIterator[base.ServerEvent]:
    async for payload in _realtime_utils.iter_json_messages(self._ws):
      if payload.get("type") == "conversation.item.deleted":
        deleted_id = payload.get("item_id")
        if isinstance(deleted_id, str):
          try:
            self._image_item_ids.remove(deleted_id)
          except ValueError:
            pass
        continue
      for event in events_from_payload(payload, model=self._model):
        yield event


class OpenAIRealtimeClient(base.LiveClient):
  """Streams tapes to an OpenAI Realtime GA WebSocket endpoint.

  Attributes:
    model: Realtime model id, e.g. `"gpt-realtime-2.1"`.
  """

  name = "openai_realtime"
  output_sample_rate = OUTPUT_SAMPLE_RATE
  supports_video = True

  def __init__(
      self,
      model: str = DEFAULT_MODEL,
      *,
      api_key: str | None = None,
      base_url: str | None = None,
      system_instruction: str | None = None,
      voice: str | None = None,
      input_transcription_model: str | None = DEFAULT_INPUT_TRANSCRIPTION_MODEL,
      max_image_history: int | None = DEFAULT_MAX_IMAGE_HISTORY,
      image_detail: str | None = None,
      truncation_retention_ratio: float | None = None,
      connect_fn: Callable[..., Any] | None = None,
  ):
    """Initializes the client.

    Args:
      model: OpenAI Realtime model id (default `"gpt-realtime-2.1"`).
      api_key: OpenAI API key; defaults to `OPENAI_API_KEY`. May be omitted when
        `base_url` targets a local loopback relay (`127.0.0.1`, `localhost`,
        `::1`).
      base_url: WebSocket endpoint URL; defaults to `OPENAI_REALTIME_URL` or
        `"wss://api.openai.com/v1/realtime"`.
      system_instruction: Optional system instruction (`session.instructions`).
      voice: Optional output voice name; `None` keeps the provider default.
      input_transcription_model: User audio transcription model id (default
        `"gpt-4o-mini-transcribe"`); `None` or `""` disables input
        transcription.
      max_image_history: Optional sliding-window cap on `input_image`
        conversation items retained on the server (`None`, the default, relies
        on OpenAI's server-side truncation).
      image_detail: Optional `input_image.detail` mode (`"auto"`, `"low"`, or
        `"high"`); `None` omits the field and uses the provider default.
      truncation_retention_ratio: Optional ratio in `(0, 1]` for
        `session.truncation = {"type": "retention_ratio", ...}`; `None` leaves
        server truncation at its default.
      connect_fn: Optional WebSocket connect callable for tests.

    Raises:
      ValueError: If `model`, `base_url`, `max_image_history`, `image_detail`,
        or `truncation_retention_ratio` is invalid, or if no API key is set for
        a non-loopback endpoint.
    """
    if not model.strip():
      raise ValueError("model must not be empty.")
    if max_image_history is not None and (
        not isinstance(max_image_history, int)
        or isinstance(max_image_history, bool)
        or max_image_history < 1
    ):
      raise ValueError(
          "max_image_history must be a positive integer or None, got"
          f" {max_image_history!r}."
      )
    normalized_detail: str | None = None
    if image_detail is not None:
      normalized_detail = image_detail.strip().lower()
      if normalized_detail not in IMAGE_DETAILS:
        raise ValueError(
            f"Unknown image_detail {image_detail!r}; expected one of"
            f" {', '.join(IMAGE_DETAILS)}."
        )
    normalized_ratio: float | None = None
    if truncation_retention_ratio is not None:
      if (
          isinstance(truncation_retention_ratio, bool)
          or not isinstance(truncation_retention_ratio, (int, float))
          or not math.isfinite(truncation_retention_ratio)
          or not 0.0 < truncation_retention_ratio <= 1.0
      ):
        raise ValueError(
            "truncation_retention_ratio must be a finite number in (0, 1] or"
            f" None, got {truncation_retention_ratio!r}."
        )
      normalized_ratio = float(truncation_retention_ratio)
    env_url = (os.environ.get("OPENAI_REALTIME_URL") or "").strip()
    raw_base = (
        base_url if base_url is not None else (env_url or DEFAULT_BASE_URL)
    )
    self._base_url = _realtime_utils.validate_ws_url(raw_base)
    raw_key = (
        api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
    )
    self._api_key = raw_key.strip() if raw_key and raw_key.strip() else None
    if self._api_key is None and not _realtime_utils.is_loopback_ws_url(
        self._base_url
    ):
      raise ValueError("No OpenAI API key: set OPENAI_API_KEY or pass api_key.")
    self.model = model
    self._system_instruction = system_instruction or None
    self._voice = voice or None
    self._input_transcription_model = (
        input_transcription_model.strip() or None
        if input_transcription_model is not None
        else None
    )
    self._max_image_history = max_image_history
    self._image_detail = normalized_detail
    self._truncation_retention_ratio = normalized_ratio
    self._connect_fn = (
        connect_fn if connect_fn is not None else ws_client.connect
    )

  def ws_url(self) -> str:
    """Returns the WebSocket URI including the `model` query parameter."""
    return _realtime_utils.build_ws_url(self._base_url, self.model)

  def request_headers(self) -> dict[str, str]:
    """Returns handshake headers for the GA protocol (no `OpenAI-Beta`)."""
    if self._api_key is None:
      return {}
    return {"Authorization": f"Bearer {self._api_key}"}

  def session_update_payload(self) -> dict[str, Any]:
    """Returns the initial GA `session.update` event payload."""
    audio_input: dict[str, Any] = {
        "format": {"type": "audio/pcm", "rate": INPUT_SAMPLE_RATE},
    }
    if self._input_transcription_model is not None:
      audio_input["transcription"] = {"model": self._input_transcription_model}
    audio_output: dict[str, Any] = {
        "format": {"type": "audio/pcm", "rate": OUTPUT_SAMPLE_RATE},
    }
    if self._voice is not None:
      audio_output["voice"] = self._voice
    session: dict[str, Any] = {
        "type": "realtime",
        "output_modalities": ["audio"],
        "audio": {"input": audio_input, "output": audio_output},
    }
    if self._system_instruction is not None:
      session["instructions"] = self._system_instruction
    if self._truncation_retention_ratio is not None:
      session["truncation"] = {
          "type": "retention_ratio",
          "retention_ratio": self._truncation_retention_ratio,
      }
    return {"type": "session.update", "session": session}

  @contextlib.asynccontextmanager
  async def connect(
      self, resume_handle: str | None = None
  ) -> AsyncIterator[base.LiveSession]:
    del resume_handle  # OpenAI Realtime does not expose resumption handles.
    with _realtime_utils.translate_ws_errors():
      async with self._connect_fn(
          self.ws_url(),
          additional_headers=self.request_headers(),
          max_size=_realtime_utils.MAX_WS_MESSAGE_BYTES,
      ) as ws:
        await ws.send(json.dumps(self.session_update_payload()))
        yield _OpenAISession(
            ws,
            model=self.model,
            max_image_history=self._max_image_history,
            image_detail=self._image_detail,
        )

  def describe(self) -> Mapping[str, Any]:
    info: dict[str, Any] = {
        "client": self.name,
        "model": self.model,
        "base_url": _realtime_utils.redact_ws_url(self._base_url),
        "system_instruction": self._system_instruction,
        "voice": self._voice,
        "input_transcription_model": self._input_transcription_model,
        "max_image_history": self._max_image_history,
    }
    if self._image_detail is not None:
      info["image_detail"] = self._image_detail
    if self._truncation_retention_ratio is not None:
      info["truncation_retention_ratio"] = self._truncation_retention_ratio
    return info
