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

"""Hermetic unit tests for the DashScope Qwen-Omni Realtime WebSocket client."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Sequence
import contextlib
import json
import os
from typing import Any
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import audio_io
from liveav_bench import inference
from liveav_bench import media as media_lib
from liveav_bench import schemas
from liveav_bench import validation
from liveav_bench.clients import base

# pylint: disable=g-import-not-at-top
try:
  from websockets import datastructures as ws_datastructures
  from websockets import exceptions as ws_exceptions
  from websockets import frames as ws_frames
  from websockets import http11 as ws_http11

  from liveav_bench.clients import qwen_omni
except ImportError as _import_err:
  raise unittest.SkipTest(
      f"Optional realtime dependencies not installed: {_import_err}"
  ) from _import_err
# pylint: enable=g-import-not-at-top

_TEST_SPEED = 20.0


def _http_response(status_code: int) -> ws_http11.Response:
  return ws_http11.Response(status_code, "status", ws_datastructures.Headers())


def _b64(data: bytes) -> str:
  return base64.b64encode(data).decode("ascii")


class _FakeWebSocket:
  """In-process fake WebSocket capturing sent JSON and replaying frames."""

  def __init__(
      self,
      incoming: Sequence[dict[str, Any] | bytes | str | Exception] = (),
      *,
      stay_open: bool = False,
      send_error: Exception | None = None,
  ):
    self._incoming = list(incoming)
    self._stay_open = stay_open
    self._send_error = send_error
    self.sent_raw: list[str] = []

  @property
  def sent(self) -> list[dict[str, Any]]:
    return [json.loads(msg) for msg in self.sent_raw]

  async def send(self, data: str) -> None:
    if self._send_error is not None:
      raise self._send_error
    self.sent_raw.append(data)

  def __aiter__(self):
    return self._iter()

  async def _iter(self):
    for item in self._incoming:
      if isinstance(item, Exception):
        raise item
      if isinstance(item, (bytes, str)):
        yield item
      else:
        yield json.dumps(item)
    if self._stay_open:
      await asyncio.Event().wait()


def _make_connect_fn(
    sockets: Sequence[_FakeWebSocket | Exception],
    calls: list[dict[str, Any]],
):
  pending = list(sockets)

  @contextlib.asynccontextmanager
  async def fake_connect(uri: str, **kwargs: Any):
    calls.append({"uri": uri, **kwargs})
    item = pending.pop(0)
    if isinstance(item, Exception):
      raise item
    yield item

  return fake_connect


class ConfigAndEndpointTest(parameterized.TestCase):

  def test_default_session_update_and_headers(self):
    with mock.patch.dict(
        os.environ, {"DASHSCOPE_API_KEY": "ds-key"}, clear=True
    ):
      client = qwen_omni.QwenOmniClient(
          system_instruction="Watch the video.",
          voice="Tina",
      )

    self.assertEqual(
        client.request_headers(), {"Authorization": "Bearer ds-key"}
    )
    self.assertEqual(
        client.ws_url(),
        "wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime"
        "?model=qwen3.8-omni-flash-realtime",
    )
    self.assertEqual(
        client.session_update_payload(),
        {
            "type": "session.update",
            "session": {
                "modalities": ["text", "audio"],
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "instructions": "Watch the video.",
                "voice": "Tina",
                "video": {"input": {"representation_compact": "normal"}},
            },
        },
    )
    self.assertNotIn(
        "turn_detection", client.session_update_payload()["session"]
    )
    self.assertEqual(client.output_sample_rate, 24000)
    self.assertTrue(client.supports_video)

  def test_representation_compact_none_mode_and_omitted(self):
    explicit_none = qwen_omni.QwenOmniClient(
        api_key="ds-key", representation_compact="NONE"
    )
    self.assertEqual(
        explicit_none.session_update_payload()["session"]["video"],
        {"input": {"representation_compact": "none"}},
    )
    omitted = qwen_omni.QwenOmniClient(
        api_key="ds-key", representation_compact=None
    )
    self.assertNotIn("video", omitted.session_update_payload()["session"])

  def test_endpoint_resolution_precedence(self):
    with mock.patch.dict(
        os.environ,
        {
            "DASHSCOPE_API_KEY": "ds-key",
            "DASHSCOPE_WORKSPACE_ID": "ws-env",
        },
        clear=True,
    ):
      from_env_ws = qwen_omni.QwenOmniClient()
      from_arg_ws = qwen_omni.QwenOmniClient(workspace_id="ws-arg")
      from_arg_url = qwen_omni.QwenOmniClient(
          base_url=(
              "wss://ap-southeast-1.maas.qwencloudapi.com/api-ws/v1/realtime"
          ),
          workspace_id="ws-arg",
      )
    self.assertEqual(
        from_env_ws.ws_url(),
        "wss://ws-env.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/realtime"
        "?model=qwen3.8-omni-flash-realtime",
    )
    self.assertEqual(
        from_arg_ws.ws_url(),
        "wss://ws-arg.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/realtime"
        "?model=qwen3.8-omni-flash-realtime",
    )
    self.assertEqual(
        from_arg_url.ws_url(),
        "wss://ap-southeast-1.maas.qwencloudapi.com/api-ws/v1/realtime"
        "?model=qwen3.8-omni-flash-realtime",
    )

  def test_loopback_base_url_allows_missing_api_key(self):
    with mock.patch.dict(os.environ, clear=True):
      client = qwen_omni.QwenOmniClient(
          base_url="ws://127.0.0.1:9700/api-ws/v1/realtime"
      )
    self.assertEqual(client.request_headers(), {})
    self.assertNotIn("api_key", client.describe())

  def test_missing_api_key_for_remote_url_raises(self):
    with mock.patch.dict(os.environ, clear=True):
      with self.assertRaisesRegex(ValueError, "DASHSCOPE_API_KEY"):
        qwen_omni.QwenOmniClient()

  @parameterized.named_parameters(
      ("empty_model", "", None, None, "normal", "model must not be empty"),
      (
          "bad_compact",
          "qwen3.8-omni-flash-realtime",
          None,
          None,
          "high",
          "Unknown representation_compact",
      ),
      (
          "bad_workspace",
          "qwen3.8-omni-flash-realtime",
          None,
          "bad/ws",
          "normal",
          "Invalid DashScope workspace_id",
      ),
      (
          "bad_scheme",
          "qwen3.8-omni-flash-realtime",
          "https://dashscope-intl.aliyuncs.com",
          None,
          "normal",
          "ws://",
      ),
  )
  def test_invalid_constructor_args_raise(
      self,
      model: str,
      base_url: str | None,
      workspace_id: str | None,
      compact: str | None,
      error_regex: str,
  ):
    with self.assertRaisesRegex(ValueError, error_regex):
      qwen_omni.QwenOmniClient(
          model,
          api_key="ds-key",
          base_url=base_url,
          workspace_id=workspace_id,
          representation_compact=compact,
      )


class EventsFromPayloadTest(parameterized.TestCase):

  def test_maps_audio_transcripts_barge_in_and_plural_usage_details(self):
    payloads = [
        {"type": "response.audio.delta", "delta": _b64(b"\x01\x00")},
        {"type": "response.output_audio.delta", "delta": _b64(b"\x02\x00")},
        {"type": "response.audio_transcript.delta", "delta": "Blue "},
        {"type": "response.output_audio_transcript.delta", "delta": "cup."},
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "transcript": "What color?",
        },
        {"type": "input_audio_buffer.speech_started"},
        {
            "type": "response.done",
            "response": {
                "id": "resp_q1",
                "status": "completed",
                "usage": {
                    "total_tokens": 250,
                    "input_tokens": 210,
                    "output_tokens": 40,
                    "input_tokens_details": {
                        "text_tokens": 40,
                        "audio_tokens": 90,
                        "video_tokens": 80,
                    },
                    "output_tokens_details": {
                        "text_tokens": 10,
                        "audio_tokens": 30,
                    },
                },
            },
        },
        {
            "type": "usage",
            "response_id": "resp_q2",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
    ]

    events: list[base.ServerEvent] = []
    for payload in payloads:
      events.extend(
          qwen_omni.events_from_payload(
              payload, model="qwen3.8-omni-flash-realtime"
          )
      )

    self.assertEqual(
        events,
        [
            base.ServerEvent(base.AUDIO, audio=b"\x01\x00"),
            base.ServerEvent(base.AUDIO, audio=b"\x02\x00"),
            base.ServerEvent(base.OUTPUT_TRANSCRIPT, text="Blue "),
            base.ServerEvent(base.OUTPUT_TRANSCRIPT, text="cup."),
            base.ServerEvent(base.INPUT_TRANSCRIPT, text="What color?"),
            base.ServerEvent(base.INTERRUPTED),
            base.ServerEvent(
                base.USAGE,
                data={
                    "provider": "qwen",
                    "cumulative": False,
                    "model": "qwen3.8-omni-flash-realtime",
                    "response_id": "resp_q1",
                    "input_tokens": 210,
                    "output_tokens": 40,
                    "total_tokens": 250,
                    "input_text_tokens": 40,
                    "input_audio_tokens": 90,
                    "input_video_tokens": 80,
                    "output_text_tokens": 10,
                    "output_audio_tokens": 30,
                },
            ),
            base.ServerEvent(base.TURN_COMPLETE),
            base.ServerEvent(
                base.USAGE,
                data={
                    "provider": "qwen",
                    "cumulative": False,
                    "model": "qwen3.8-omni-flash-realtime",
                    "response_id": "resp_q2",
                    "input_tokens": 10,
                    "output_tokens": 5,
                },
            ),
        ],
    )

  @parameterized.named_parameters(
      ("throttling", {"code": "Throttling", "message": "rate limit"}),
      ("internal", {"code": "internal_error", "message": "retry"}),
  )
  def test_transient_error_raises_connection_error(self, error: dict[str, str]):
    with self.assertRaises(ConnectionError):
      list(qwen_omni.events_from_payload({"type": "error", "error": error}))

  def test_fatal_error_raises_runtime_error(self):
    with self.assertRaises(RuntimeError):
      list(
          qwen_omni.events_from_payload({
              "type": "error",
              "error": {"code": "InvalidParameter", "message": "bad format"},
          })
      )


class QwenOmniSessionTest(parameterized.TestCase):

  def test_buffers_images_until_first_audio_chunk_and_flushes_fifo(self):
    ws = _FakeWebSocket()
    client = qwen_omni.QwenOmniClient(
        api_key="ds-key",
        connect_fn=_make_connect_fn([ws], []),
    )

    async def exercise():
      async with client.connect() as session:
        await session.send_frame(b"frame-0")
        await session.send_frame(b"frame-1")
        # Only session.update should be on the wire before the first audio.
        self.assertEqual([m["type"] for m in ws.sent], ["session.update"])
        await session.send_audio(b"\x01\x00" * 1024, 16000)
        await session.send_frame(b"frame-2")
        # Non-16kHz audio resamples to 16 kHz.
        await session.send_audio(b"\x02\x00" * 1536, 24000)
        await session.end_audio()

    asyncio.run(exercise())

    sent = ws.sent
    self.assertEqual(
        [m["type"] for m in sent],
        [
            "session.update",
            "input_audio_buffer.append",
            "input_image_buffer.append",
            "input_image_buffer.append",
            "input_image_buffer.append",
            "input_audio_buffer.append",
        ],
    )
    # Raw base64 JPEG (no data URL prefix).
    self.assertEqual(
        [m["image"] for m in sent[2:5]],
        [_b64(b"frame-0"), _b64(b"frame-1"), _b64(b"frame-2")],
    )
    self.assertLen(base64.b64decode(sent[5]["audio"]), 1024 * 2)
    self.assertNotIn("response.create", [m["type"] for m in sent])

  def test_frames_without_any_audio_are_never_sent(self):
    ws = _FakeWebSocket()
    client = qwen_omni.QwenOmniClient(
        api_key="ds-key",
        connect_fn=_make_connect_fn([ws], []),
    )

    async def exercise():
      async with client.connect() as session:
        await session.send_frame(b"orphan-frame")
        await session.end_audio()

    asyncio.run(exercise())
    self.assertEqual([m["type"] for m in ws.sent], ["session.update"])

  def test_transient_ws_errors_translate_and_fatal_propagate(self):
    transient = qwen_omni.QwenOmniClient(
        api_key="ds-key",
        connect_fn=_make_connect_fn(
            [ws_exceptions.InvalidStatus(_http_response(503))], []
        ),
    )
    fatal = qwen_omni.QwenOmniClient(
        api_key="ds-key",
        connect_fn=_make_connect_fn(
            [
                _FakeWebSocket([
                    ws_exceptions.ConnectionClosed(
                        ws_frames.Close(1008, "forbidden"), None
                    )
                ])
            ],
            [],
        ),
    )

    async def open_transient():
      async with transient.connect():
        pass

    async def recv_fatal():
      async with fatal.connect() as session:
        await session.receive().__anext__()

    with self.assertRaises(ConnectionError):
      asyncio.run(open_transient())
    with self.assertRaises(ws_exceptions.ConnectionClosed):
      asyncio.run(recv_fatal())

  def test_run_tape_enforces_audio_before_frame_at_t0_and_logs_usage(self):
    root = self.create_tempdir().full_path
    tape = schemas.Tape(
        tape_id="q1", tape_dir="/unused", duration_s=0.2, expectations=()
    )
    tone = (900).to_bytes(2, "little", signed=True) * 4800
    ws = _FakeWebSocket(
        [
            {"type": "response.audio.delta", "delta": _b64(tone)},
            {"type": "response.audio_transcript.delta", "delta": "Green."},
            {
                "type": "response.done",
                "response": {
                    "id": "qr1",
                    "status": "completed",
                    "usage": {
                        "input_tokens": 180,
                        "output_tokens": 25,
                        "total_tokens": 205,
                        "input_tokens_details": {
                            "audio_tokens": 100,
                            "video_tokens": 80,
                        },
                    },
                },
            },
        ],
        stay_open=True,
    )
    client = qwen_omni.QwenOmniClient(
        base_url="ws://127.0.0.1:9700/api-ws/v1/realtime",
        connect_fn=_make_connect_fn([ws], []),
    )
    # Frame at t=0.0 is dispatched before audio chunk 0 by inference._Streamer.
    media = media_lib.Media(
        audio_chunks=[b"\x00\x00" * 1024, b"\x00\x00" * 1024],
        sample_rate=16000,
        chunk_samples=1024,
        frames=[
            media_lib.Frame(0.0, b"\xff\xd8f0\xff\xd9"),
            media_lib.Frame(0.1, b"\xff\xd8f1\xff\xd9"),
        ],
    )
    rollout_dir = os.path.join(root, "rollouts", "q1")
    result = asyncio.run(
        inference.run_tape(
            tape, client, rollout_dir, media=media, speed=_TEST_SPEED
        )
    )

    self.assertEqual(
        result, inference.TapeResult("q1", "completed", sessions=1)
    )
    self.assertEmpty(validation.rollout_dir_errors(rollout_dir))
    sent_types = [m["type"] for m in ws.sent]
    self.assertEqual(sent_types[0], "session.update")
    self.assertEqual(sent_types[1], "input_audio_buffer.append")
    self.assertEqual(sent_types[2], "input_image_buffer.append")
    self.assertNotIn("response.create", sent_types)
    wav_info = audio_io.read_wav_info(os.path.join(rollout_dir, "output.wav"))
    self.assertEqual(wav_info.sample_rate, 24000)
    with open(
        os.path.join(rollout_dir, schemas.EVENTS_FILENAME), encoding="utf-8"
    ) as f:
      events = [json.loads(line) for line in f]
    usage_events = [e for e in events if e.get("type") == "usage"]
    self.assertLen(usage_events, 1)
    self.assertEqual(usage_events[0]["provider"], "qwen")
    self.assertEqual(usage_events[0]["input_video_tokens"], 80)
    self.assertNotIn("input_image_tokens", usage_events[0])

  @parameterized.named_parameters(
      ("throttling_rate_quota", "Throttling.RateQuota"),
      ("throttling_allocation", "Throttling.AllocationQuota"),
      ("internal_error_pascal", "InternalError"),
      ("internal_error_algo", "InternalError.Algo"),
      ("service_unavailable_pascal", "ServiceUnavailable"),
      ("request_timeout_pascal", "RequestTimeOut"),
      ("system_error_pascal", "SystemError"),
  )
  def test_dashscope_pascal_and_scoped_transient_errors_raise_connection_error(
      self, code: str
  ):
    with self.assertRaises(ConnectionError):
      list(
          qwen_omni.events_from_payload({
              "type": "error",
              "error": {"code": code, "message": "try again"},
          })
      )

  def test_benign_server_errors_are_ignored(self):
    self.assertEmpty(
        list(
            qwen_omni.events_from_payload({
                "type": "error",
                "error": {
                    "code": "response_cancel_not_active",
                    "message": "no active response",
                },
            })
        )
    )

  def test_failed_response_done_emits_usage_before_raising(self):
    gen = qwen_omni.events_from_payload(
        {
            "type": "response.done",
            "response": {
                "id": "r_fail",
                "status": "failed",
                "usage": {"input_tokens": 50, "output_tokens": 5},
                "status_details": {
                    "error": {
                        "code": "Throttling.RateQuota",
                        "message": "rate limited",
                    }
                },
            },
        },
        model="qwen3.8-omni-flash-realtime",
    )
    first = next(gen)
    self.assertEqual(first.kind, base.USAGE)
    assert first.data is not None
    self.assertEqual(first.data["input_tokens"], 50)
    with self.assertRaises(ConnectionError):
      next(gen)

  @parameterized.named_parameters(
      ("invalid_base64", "not-valid-base64!!!"),
      ("odd_byte_length", _b64(b"\x01\x02\x03")),
  )
  def test_invalid_audio_deltas_raise_value_error(self, bad_delta: str):
    with self.assertRaises(ValueError):
      list(
          qwen_omni.events_from_payload({
              "type": "response.audio.delta",
              "delta": bad_delta,
          })
      )

  def test_base_url_resolution_precedence_and_blank_env_fallback(self):
    # Explicit workspace_id takes precedence over DASHSCOPE_REALTIME_URL.
    with mock.patch.dict(
        os.environ,
        {
            "DASHSCOPE_API_KEY": "k",
            "DASHSCOPE_REALTIME_URL": "wss://env.example.com/v1/realtime",
            "DASHSCOPE_WORKSPACE_ID": "env-ws",
        },
        clear=True,
    ):
      c1 = qwen_omni.QwenOmniClient(workspace_id="arg-ws")
      c2 = qwen_omni.QwenOmniClient()
    self.assertEqual(
        c1.describe()["base_url"],
        "wss://arg-ws.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/realtime",
    )
    self.assertEqual(
        c2.describe()["base_url"],
        "wss://env.example.com/v1/realtime",
    )

    # Empty/whitespace env vars fall back to DEFAULT_BASE_URL.
    with mock.patch.dict(
        os.environ,
        {
            "DASHSCOPE_API_KEY": "k",
            "DASHSCOPE_REALTIME_URL": "   ",
            "DASHSCOPE_WORKSPACE_ID": "",
        },
        clear=True,
    ):
      c3 = qwen_omni.QwenOmniClient()
    self.assertEqual(c3.describe()["base_url"], qwen_omni.DEFAULT_BASE_URL)

    # Explicit blank workspace_id is rejected.
    with self.assertRaises(ValueError):
      qwen_omni.QwenOmniClient(api_key="k", workspace_id="  ")

  def test_pending_frames_are_bounded_and_preserved_on_mid_flush_failure(self):
    ws = _FakeWebSocket()
    client = qwen_omni.QwenOmniClient(
        api_key="k", connect_fn=_make_connect_fn([ws], [])
    )

    async def stream_many_before_audio():
      async with client.connect() as session:
        for i in range(qwen_omni._MAX_PENDING_FRAMES + 5):
          await session.send_frame(f"frame-{i}".encode("ascii"))
        await session.send_audio(b"\x00\x00" * 16, 16000)

    asyncio.run(stream_many_before_audio())
    images = [
        base64.b64decode(m["image"]).decode("ascii")
        for m in ws.sent
        if m["type"] == "input_image_buffer.append"
    ]
    self.assertLen(images, qwen_omni._MAX_PENDING_FRAMES)
    self.assertEqual(images[0], "frame-5")
    self.assertEqual(images[-1], f"frame-{qwen_omni._MAX_PENDING_FRAMES + 4}")

    # If flushing fails on the second buffered frame, that frame stays queued.
    ws2 = _FakeWebSocket()
    fail_once_err = ws_exceptions.ConnectionClosed(
        ws_frames.Close(1011, "blip"), None
    )
    orig_send = ws2.send
    image_sends = 0

    async def flaky_send(data: str) -> None:
      nonlocal image_sends
      if json.loads(data).get("type") == "input_image_buffer.append":
        image_sends += 1
        if image_sends == 2:
          raise fail_once_err
      await orig_send(data)

    ws2.send = flaky_send  # type: ignore[method-assign]
    client2 = qwen_omni.QwenOmniClient(
        api_key="k", connect_fn=_make_connect_fn([ws2], [])
    )

    async def flush_with_failure():
      async with client2.connect() as session:
        await session.send_frame(b"f1")
        await session.send_frame(b"f2")
        with self.assertRaises(ConnectionError):
          await session.send_audio(b"\x00\x00" * 16, 16000)
        await session.send_frame(b"f3")

    asyncio.run(flush_with_failure())
    recovered = [
        base64.b64decode(m["image"])
        for m in ws2.sent
        if m["type"] == "input_image_buffer.append"
    ]
    self.assertEqual(recovered, [b"f1", b"f2", b"f3"])

  @parameterized.named_parameters(
      ("malformed_json", "{not-json"),
      ("non_utf8_bytes", b"\xff\xfe"),
  )
  def test_receive_rejects_malformed_frames(self, raw_frame: str | bytes):
    ws = _FakeWebSocket([raw_frame])
    client = qwen_omni.QwenOmniClient(
        api_key="k", connect_fn=_make_connect_fn([ws], [])
    )

    async def recv_one():
      async with client.connect() as session:
        await session.receive().__anext__()

    with self.assertRaises(ValueError):
      asyncio.run(recv_one())

  def test_send_errors_during_connect_audio_and_frame_translate(self):
    err = ws_exceptions.ConnectionClosed(ws_frames.Close(1011, "drop"), None)
    ws_connect = _FakeWebSocket(send_error=err)
    c_connect = qwen_omni.QwenOmniClient(
        api_key="k", connect_fn=_make_connect_fn([ws_connect], [])
    )

    async def open_only():
      async with c_connect.connect():
        pass

    with self.assertRaises(ConnectionError):
      asyncio.run(open_only())

    ws_audio = _FakeWebSocket()
    c_audio = qwen_omni.QwenOmniClient(
        api_key="k", connect_fn=_make_connect_fn([ws_audio], [])
    )

    async def audio_fail():
      async with c_audio.connect() as session:
        ws_audio._send_error = err
        await session.send_audio(b"\x00\x00" * 16, 16000)

    with self.assertRaises(ConnectionError):
      asyncio.run(audio_fail())

    ws_frame = _FakeWebSocket()
    c_frame = qwen_omni.QwenOmniClient(
        api_key="k", connect_fn=_make_connect_fn([ws_frame], [])
    )

    async def frame_fail():
      async with c_frame.connect() as session:
        await session.send_audio(b"\x00\x00" * 16, 16000)
        ws_frame._send_error = err
        await session.send_frame(b"jpg")

    with self.assertRaises(ConnectionError):
      asyncio.run(frame_fail())

  def test_ignores_benign_image_before_audio_turn_boundary_error(self):
    events = list(
        qwen_omni.events_from_payload({
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "Error append image before append audio.",
            },
        })
    )
    self.assertEmpty(events)
    with self.assertRaises(RuntimeError):
      list(
          qwen_omni.events_from_payload({
              "type": "error",
              "error": {
                  "type": "invalid_request_error",
                  "message": "Invalid voice parameter.",
              },
          })
      )

  @parameterized.parameters("input_audio_buffer.committed", "response.done")
  def test_regating_frames_after_turn_reset_event(self, reset_type: str):
    payload: dict[str, Any] = {"type": reset_type}
    if reset_type == "response.done":
      payload["response"] = {"status": "completed"}
    ws = _FakeWebSocket([payload])
    client = qwen_omni.QwenOmniClient(
        api_key="ds-key",
        connect_fn=_make_connect_fn([ws], []),
    )

    async def exercise():
      async with client.connect() as session:
        await session.send_audio(b"\x01\x00" * 1024, 16000)
        await session.send_frame(b"frame-before")
        events = [e async for e in session.receive()]
        if reset_type == "response.done":
          self.assertEqual(events, [base.ServerEvent(base.TURN_COMPLETE)])
        else:
          self.assertEmpty(events)
        count_after_reset = len(ws.sent)
        await session.send_frame(b"frame-after-reset")
        # Must stay buffered until the next audio chunk.
        self.assertLen(ws.sent, count_after_reset)
        await session.send_audio(b"\x02\x00" * 1024, 16000)

    asyncio.run(exercise())
    self.assertEqual(
        [m["type"] for m in ws.sent],
        [
            "session.update",
            "input_audio_buffer.append",
            "input_image_buffer.append",
            "input_audio_buffer.append",
            "input_image_buffer.append",
        ],
    )


if __name__ == "__main__":
  absltest.main()
