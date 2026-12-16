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

"""Alibaba Cloud DashScope Qwen-Omni Realtime WebSocket client.

Streams 16 kHz mono 16-bit PCM audio via `input_audio_buffer.append` and 1 fps
JPEG video frames via `input_image_buffer.append`, enforcing DashScope's wire
ordering rule that at least one audio chunk must precede each batch of image
frames at session start and after turn boundaries
(`input_audio_buffer.committed` / `response.done`); frames arriving before audio
are buffered and flushed in FIFO order immediately after the next audio chunk.

Keeps the provider's default turn detection (never calls `response.create`),
configures `session.video.input.representation_compact` before streaming starts,
and logs per-response token usage from `response.done` into `events.jsonl`.

Needs `pip install "liveav_bench[realtime]"` (or `websockets>=13.0`) and an API
key in `DASHSCOPE_API_KEY` (optional when `base_url` targets a loopback relay).
"""

from __future__ import annotations

import asyncio
import base64
import collections
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
import contextlib
import json
import logging
import os
import re
from typing import Any

from websockets.asyncio import client as ws_client

from liveav_bench.clients import _realtime_utils
from liveav_bench.clients import base

DEFAULT_MODEL = "qwen3.8-omni-flash-realtime"
DEFAULT_BASE_URL = "wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime"
WORKSPACE_BASE_URL_TEMPLATE = (
    "wss://{workspace_id}.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/realtime"
)
INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
DEFAULT_REPRESENTATION_COMPACT = "normal"
REPRESENTATION_COMPACT_MODES = ("none", "normal")

resample_pcm16 = _realtime_utils.resample_pcm16

_WORKSPACE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]*$")
# Cap pre-audio buffered frames so absent/delayed audio cannot grow memory.
_MAX_PENDING_FRAMES = 60
_AUDIO_DELTA_TYPES = frozenset({
    "response.audio.delta",
    "response.output_audio.delta",
})
_OUTPUT_TRANSCRIPT_DELTA_TYPES = frozenset({
    "response.audio_transcript.delta",
    "response.output_audio_transcript.delta",
})
_BENIGN_ERROR_CODES = frozenset({
    "conversation_already_has_active_response",
    "input_audio_buffer_commit_empty",
    "response_cancel_not_active",
})
_BENIGN_ERROR_MESSAGES = (
    # DashScope resets its server-side input_audio_buffer after turn completion;
    # a 1 fps image append in flight across that boundary returns a non-fatal
    # invalid_request_error without dropping or clearing the session.
    "append image before append audio",
)
_TURN_RESET_EVENT_TYPES = frozenset({
    "input_audio_buffer.committed",
    "response.done",
})
_TRANSIENT_ERROR_CODES = frozenset({
    "insufficient_capacity",
    "internal_error",
    "internalerror",
    "limitexceeded",
    "overloaded",
    "rate_limit_exceeded",
    "ratelimitexceeded",
    "requesttimeout",
    "server_error",
    "service_unavailable",
    "serviceunavailable",
    "session_expired",
    "systemerror",
    "throttling",
    "timeout",
})
_TRANSIENT_ERROR_TYPES = frozenset({
    "rate_limit_error",
    "server_error",
    "service_unavailable",
    "throttling",
})


def _maybe_raise_server_error(error: Any) -> None:
  """Raises `ConnectionError` on transient errors, else `RuntimeError`."""
  if not isinstance(error, Mapping):
    raise RuntimeError(f"Qwen-Omni Realtime error: {error!r}")
  code = str(error.get("code") or "")
  err_type = str(error.get("type") or "")
  message = str(error.get("message") or error)
  code_lower = code.lower()
  code_prefix = code_lower.split(".", 1)[0]
  type_lower = err_type.lower()
  if code_lower in _BENIGN_ERROR_CODES:
    logging.debug(
        "Ignoring benign Qwen-Omni Realtime error %s: %s", code, message
    )
    return
  msg_lower = message.lower()
  if (
      not code_lower
      and type_lower == "invalid_request_error"
      and any(pat in msg_lower for pat in _BENIGN_ERROR_MESSAGES)
  ):
    logging.warning(
        "Ignoring non-fatal Qwen-Omni Realtime turn-boundary error: %s",
        message,
    )
    return
  label = code or err_type or "unknown"
  if (
      code_lower in _TRANSIENT_ERROR_CODES
      or code_prefix in _TRANSIENT_ERROR_CODES
      or type_lower in _TRANSIENT_ERROR_TYPES
  ):
    raise ConnectionError(
        f"Qwen-Omni Realtime transient error ({label}): {message}"
    )
  raise RuntimeError(f"Qwen-Omni Realtime error ({label}): {message}")


def events_from_payload(
    payload: Mapping[str, Any],
    *,
    model: str | None = None,
) -> Iterator[base.ServerEvent]:
  """Yields `ServerEvent`s translated from one Qwen-Omni Realtime JSON event.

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
            provider="qwen",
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
  elif event_type == "usage":
    usage = payload.get("usage")
    raw_id = payload.get("response_id")
    response_id = raw_id if isinstance(raw_id, str) and raw_id else None
    if isinstance(usage, Mapping):
      usage_data = _realtime_utils.parse_openai_style_usage(
          usage,
          provider="qwen",
          model=model,
          response_id=response_id,
          cumulative=False,
      )
      if usage_data:
        yield base.ServerEvent(base.USAGE, data=usage_data)
  elif event_type == "error":
    _maybe_raise_server_error(payload.get("error"))


class _QwenOmniSession(base.LiveSession):
  """Wraps one open DashScope Qwen-Omni Realtime WebSocket connection."""

  def __init__(self, ws: Any, *, model: str):
    self._ws = ws
    self._model = model
    self._audio_sent = False
    self._pending_frames: collections.deque[bytes] = collections.deque(
        maxlen=_MAX_PENDING_FRAMES
    )
    self._send_lock = asyncio.Lock()

  async def _send_json(self, payload: Mapping[str, Any]) -> None:
    with _realtime_utils.translate_ws_errors():
      await self._ws.send(json.dumps(payload))

  async def _send_image(self, jpeg: bytes) -> None:
    encoded = base64.b64encode(jpeg).decode("ascii")
    await self._send_json({
        "type": "input_image_buffer.append",
        "image": encoded,
    })

  async def _flush_pending_frames(self) -> None:
    while self._pending_frames and self._audio_sent:
      await self._send_image(self._pending_frames[0])
      self._pending_frames.popleft()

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
      self._audio_sent = True
      await self._flush_pending_frames()

  async def send_frame(self, jpeg: bytes) -> None:
    if not jpeg:
      return
    async with self._send_lock:
      if not self._audio_sent:
        # DashScope requires at least one audio chunk before the first image.
        self._pending_frames.append(jpeg)
        return
      await self._flush_pending_frames()
      if not self._audio_sent:
        self._pending_frames.append(jpeg)
        return
      await self._send_image(jpeg)

  async def end_audio(self) -> None:
    # Provider-default server VAD commits turns automatically; never force a
    # turn with `response.create`. Any buffered frames without prior audio stay
    # unsent so the audio-before-image wire invariant is preserved.
    return None

  async def receive(self) -> AsyncIterator[base.ServerEvent]:
    async for payload in _realtime_utils.iter_json_messages(self._ws):
      if payload.get("type") in _TURN_RESET_EVENT_TYPES:
        # DashScope clears its server-side audio buffer at turn boundaries; gate
        # subsequent image frames behind the next audio chunk.
        self._audio_sent = False
      for event in events_from_payload(payload, model=self._model):
        yield event


def _validate_workspace_id(raw_ws_id: str) -> str:
  """Validates `raw_ws_id` and returns its DashScope workspace WebSocket URL."""
  cleaned = raw_ws_id.strip()
  if not cleaned or not _WORKSPACE_ID_RE.match(cleaned):
    raise ValueError(
        f"Invalid DashScope workspace_id {raw_ws_id!r}; expected"
        " alphanumeric characters and hyphens."
    )
  return WORKSPACE_BASE_URL_TEMPLATE.format(workspace_id=cleaned)


def _resolve_base_url(base_url: str | None, workspace_id: str | None) -> str:
  """Resolves the DashScope Realtime WebSocket endpoint URL."""
  if base_url is not None:
    return _realtime_utils.validate_ws_url(base_url)
  if workspace_id is not None:
    return _validate_workspace_id(workspace_id)
  env_url = (os.environ.get("DASHSCOPE_REALTIME_URL") or "").strip()
  if env_url:
    return _realtime_utils.validate_ws_url(env_url)
  env_ws_id = (os.environ.get("DASHSCOPE_WORKSPACE_ID") or "").strip()
  if env_ws_id:
    return _validate_workspace_id(env_ws_id)
  return DEFAULT_BASE_URL


class QwenOmniClient(base.LiveClient):
  """Streams tapes to an Alibaba Cloud DashScope Qwen-Omni Realtime endpoint.

  Attributes:
    model: Realtime model id, e.g. `"qwen3.8-omni-flash-realtime"`.
  """

  name = "qwen_omni"
  output_sample_rate = OUTPUT_SAMPLE_RATE
  supports_video = True

  def __init__(
      self,
      model: str = DEFAULT_MODEL,
      *,
      api_key: str | None = None,
      base_url: str | None = None,
      workspace_id: str | None = None,
      system_instruction: str | None = None,
      voice: str | None = None,
      representation_compact: str | None = DEFAULT_REPRESENTATION_COMPACT,
      connect_fn: Callable[..., Any] | None = None,
  ):
    """Initializes the client.

    Args:
      model: Qwen-Omni Realtime model id (default
        `"qwen3.8-omni-flash-realtime"`).
      api_key: DashScope API key; defaults to `DASHSCOPE_API_KEY`. May be
        omitted when `base_url` targets a local loopback relay.
      base_url: Optional WebSocket URL override (for example
        `"wss://ap-southeast-1.maas.qwencloudapi.com/api-ws/v1/realtime"` or a
        local relay URL). Precedence: explicit `base_url`, explicit
        `workspace_id`, `DASHSCOPE_REALTIME_URL`, `DASHSCOPE_WORKSPACE_ID`, then
        `DEFAULT_BASE_URL`.
      workspace_id: Optional DashScope workspace id used to fill
        `WORKSPACE_BASE_URL_TEMPLATE`.
      system_instruction: Optional system instruction (`session.instructions`).
      voice: Optional output voice name; `None` keeps the provider default.
      representation_compact: Video token compaction mode (`"none"` or
        `"normal"`, case-insensitive); `None` omits the field.
      connect_fn: Optional WebSocket connect callable for tests.

    Raises:
      ValueError: If `model`, `base_url`, `workspace_id`, or
        `representation_compact` is invalid, or if no API key is set for a
        non-loopback endpoint.
    """
    if not model.strip():
      raise ValueError("model must not be empty.")
    normalized_compact: str | None = None
    if representation_compact is not None:
      normalized_compact = representation_compact.strip().lower()
      if normalized_compact not in REPRESENTATION_COMPACT_MODES:
        choices = ", ".join(REPRESENTATION_COMPACT_MODES)
        raise ValueError(
            f"Unknown representation_compact {representation_compact!r};"
            f" expected one of {choices}."
        )
    self._base_url = _resolve_base_url(base_url, workspace_id)
    raw_key = (
        api_key if api_key is not None else os.environ.get("DASHSCOPE_API_KEY")
    )
    self._api_key = raw_key.strip() if raw_key and raw_key.strip() else None
    if self._api_key is None and not _realtime_utils.is_loopback_ws_url(
        self._base_url
    ):
      raise ValueError(
          "No DashScope API key: set DASHSCOPE_API_KEY or pass api_key."
      )
    self.model = model
    self._system_instruction = system_instruction or None
    self._voice = voice or None
    self._representation_compact = normalized_compact
    self._connect_fn = (
        connect_fn if connect_fn is not None else ws_client.connect
    )

  def ws_url(self) -> str:
    """Returns the WebSocket URI including the `model` query parameter."""
    return _realtime_utils.build_ws_url(self._base_url, self.model)

  def request_headers(self) -> dict[str, str]:
    """Returns handshake headers for DashScope Realtime."""
    if self._api_key is None:
      return {}
    return {"Authorization": f"Bearer {self._api_key}"}

  def session_update_payload(self) -> dict[str, Any]:
    """Returns the initial `session.update` event payload."""
    session: dict[str, Any] = {
        "modalities": ["text", "audio"],
        "input_audio_format": "pcm16",
        "output_audio_format": "pcm16",
    }
    if self._system_instruction is not None:
      session["instructions"] = self._system_instruction
    if self._voice is not None:
      session["voice"] = self._voice
    if self._representation_compact is not None:
      session["video"] = {
          "input": {"representation_compact": self._representation_compact}
      }
    return {"type": "session.update", "session": session}

  @contextlib.asynccontextmanager
  async def connect(
      self, resume_handle: str | None = None
  ) -> AsyncIterator[base.LiveSession]:
    del resume_handle  # Qwen-Omni Realtime does not expose resumption handles.
    with _realtime_utils.translate_ws_errors():
      async with self._connect_fn(
          self.ws_url(),
          additional_headers=self.request_headers(),
          max_size=_realtime_utils.MAX_WS_MESSAGE_BYTES,
      ) as ws:
        await ws.send(json.dumps(self.session_update_payload()))
        yield _QwenOmniSession(ws, model=self.model)

  def describe(self) -> Mapping[str, Any]:
    return {
        "client": self.name,
        "model": self.model,
        "base_url": _realtime_utils.redact_ws_url(self._base_url),
        "system_instruction": self._system_instruction,
        "voice": self._voice,
        "representation_compact": self._representation_compact,
    }
