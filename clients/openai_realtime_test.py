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

"""Hermetic unit tests for the OpenAI Realtime GA WebSocket client."""

from __future__ import annotations

import array
import asyncio
import base64
from collections.abc import Sequence
import contextlib
import json
import math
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

  from liveav_bench.clients import openai_realtime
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


class ResamplePcm16Test(parameterized.TestCase):

  def test_round_trip_16k_to_24k_to_16k_preserves_sine_wave(self):
    src_rate = 16000
    dst_rate = 24000
    n_samples = 1024  # 64 ms chunk at 16 kHz.
    freq_hz = 440.0
    src = array.array(
        "h",
        [
            round(12000 * math.sin(2.0 * math.pi * freq_hz * i / src_rate))
            for i in range(n_samples)
        ],
    )
    src_bytes = src.tobytes()

    up_bytes = openai_realtime.resample_pcm16(src_bytes, src_rate, dst_rate)
    self.assertLen(up_bytes, 1536 * 2)

    down_bytes = openai_realtime.resample_pcm16(up_bytes, dst_rate, src_rate)
    self.assertLen(down_bytes, n_samples * 2)

    down = array.array("h")
    down.frombytes(down_bytes)
    # Interior samples track the 440 Hz waveform closely under linear
    # interpolation.
    max_err = max(abs(src[i] - down[i]) for i in range(4, n_samples - 4))
    self.assertLess(max_err, 450)

  def test_same_rate_and_empty_inputs_return_unchanged(self):
    pcm = b"\x01\x00\xfe\xff"
    self.assertEqual(openai_realtime.resample_pcm16(pcm, 24000, 24000), pcm)
    self.assertEqual(openai_realtime.resample_pcm16(b"", 16000, 24000), b"")

  @parameterized.named_parameters(
      ("odd_bytes", b"\x01\x02\x03", 16000, 24000, "even"),
      ("zero_src", b"\x00\x00", 0, 24000, "positive"),
      ("negative_dst", b"\x00\x00", 16000, -1, "positive"),
  )
  def test_invalid_inputs_raise_value_error(
      self, pcm: bytes, src_rate: int, dst_rate: int, error_regex: str
  ):
    with self.assertRaisesRegex(ValueError, error_regex):
      openai_realtime.resample_pcm16(pcm, src_rate, dst_rate)


class ConfigAndHeadersTest(parameterized.TestCase):

  def test_ga_session_update_and_no_beta_header(self):
    client = openai_realtime.OpenAIRealtimeClient(
        api_key="sk-test",
        system_instruction="You can see the user's camera.",
        voice="marin",
        input_transcription_model="gpt-4o-mini-transcribe",
    )

    headers = client.request_headers()
    self.assertEqual(headers, {"Authorization": "Bearer sk-test"})
    self.assertNotIn("openai-beta", {k.lower() for k in headers})
    self.assertEqual(
        client.ws_url(),
        "wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1",
    )
    self.assertEqual(
        client.session_update_payload(),
        {
            "type": "session.update",
            "session": {
                "type": "realtime",
                "output_modalities": ["audio"],
                "instructions": "You can see the user's camera.",
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "transcription": {"model": "gpt-4o-mini-transcribe"},
                    },
                    "output": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "voice": "marin",
                    },
                },
            },
        },
    )
    session = client.session_update_payload()["session"]
    self.assertNotIn("turn_detection", session["audio"]["input"])
    self.assertNotIn("modalities", session)
    self.assertNotIn("input_audio_format", session)
    self.assertNotIn("output_audio_format", session)
    self.assertEqual(client.output_sample_rate, 24000)
    self.assertTrue(client.supports_video)

  def test_defaults_enable_input_transcription_and_no_image_cap(self):
    client = openai_realtime.OpenAIRealtimeClient(api_key="sk-test")
    self.assertIsNone(client.describe()["max_image_history"])
    self.assertEqual(
        client.describe()["input_transcription_model"],
        openai_realtime.DEFAULT_INPUT_TRANSCRIPTION_MODEL,
    )
    self.assertEqual(
        client.session_update_payload()["session"]["audio"]["input"][
            "transcription"
        ],
        {"model": openai_realtime.DEFAULT_INPUT_TRANSCRIPTION_MODEL},
    )

    for disabled in (None, "", "  "):
      c = openai_realtime.OpenAIRealtimeClient(
          api_key="sk-test", input_transcription_model=disabled
      )
      self.assertIsNone(c.describe()["input_transcription_model"])
      self.assertNotIn(
          "transcription",
          c.session_update_payload()["session"]["audio"]["input"],
      )

  @parameterized.parameters(
      "ws://127.0.0.1:9600/v1/realtime",
      "ws://localhost:9600/v1/realtime",
      "ws://[::1]:9600/v1/realtime",
  )
  def test_loopback_base_url_does_not_require_api_key(self, url: str):
    with mock.patch.dict(os.environ, clear=True):
      client = openai_realtime.OpenAIRealtimeClient(
          "gpt-realtime-2", base_url=url
      )
    self.assertEqual(client.request_headers(), {})
    self.assertEqual(client.ws_url(), f"{url}?model=gpt-realtime-2")
    self.assertNotIn("api_key", client.describe())

  def test_env_url_and_query_redaction(self):
    with mock.patch.dict(
        os.environ,
        {
            "OPENAI_API_KEY": "sk-env",
            "OPENAI_REALTIME_URL": (
                "wss://example.test/v1/realtime?token=secret&model=old"
            ),
        },
        clear=True,
    ):
      client = openai_realtime.OpenAIRealtimeClient("gpt-realtime-2.1")
    self.assertEqual(
        client.ws_url(),
        "wss://example.test/v1/realtime?token=secret&model=gpt-realtime-2.1",
    )
    self.assertEqual(
        client.describe()["base_url"], "wss://example.test/v1/realtime"
    )

  def test_missing_api_key_for_remote_url_raises(self):
    with mock.patch.dict(os.environ, clear=True):
      with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
        openai_realtime.OpenAIRealtimeClient()

  @parameterized.named_parameters(
      ("empty_model", "", None, 60, "model must not be empty"),
      ("http_url", "gpt-realtime-2.1", "https://api.openai.com", 60, "ws://"),
      ("empty_url", "gpt-realtime-2.1", "  ", 60, "base_url must not be empty"),
      ("zero_history", "gpt-realtime-2.1", None, 0, "max_image_history"),
      ("neg_history", "gpt-realtime-2.1", None, -5, "max_image_history"),
      ("bool_history", "gpt-realtime-2.1", None, True, "max_image_history"),
  )
  def test_invalid_constructor_args_raise(
      self,
      model: str,
      base_url: str | None,
      max_image_history: Any,
      error_regex: str,
  ):
    with self.assertRaisesRegex(ValueError, error_regex):
      openai_realtime.OpenAIRealtimeClient(
          model,
          api_key="sk-test",
          base_url=base_url,
          max_image_history=max_image_history,
      )


class EventsFromPayloadTest(parameterized.TestCase):

  def test_maps_ga_and_legacy_deltas_transcripts_barge_in_and_usage(self):
    payloads = [
        {"type": "response.output_audio.delta", "delta": _b64(b"\x01\x00")},
        {"type": "response.audio.delta", "delta": _b64(b"\x02\x00")},
        {"type": "response.output_audio_transcript.delta", "delta": "Hello "},
        {"type": "response.audio_transcript.delta", "delta": "world"},
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "transcript": "What is this?",
        },
        {"type": "input_audio_buffer.speech_started"},
        {
            "type": "response.done",
            "response": {
                "id": "resp_123",
                "status": "completed",
                "usage": {
                    "total_tokens": 821,
                    "input_tokens": 789,
                    "output_tokens": 32,
                    "input_token_details": {
                        "text_tokens": 200,
                        "audio_tokens": 476,
                        "image_tokens": 113,
                        "cached_tokens": 640,
                        "cached_tokens_details": {
                            "text_tokens": 156,
                            "audio_tokens": 384,
                            "image_tokens": 100,
                        },
                    },
                    "output_token_details": {
                        "text_tokens": 9,
                        "audio_tokens": 23,
                    },
                },
            },
        },
    ]

    events: list[base.ServerEvent] = []
    for payload in payloads:
      events.extend(
          openai_realtime.events_from_payload(payload, model="gpt-realtime-2.1")
      )

    self.assertEqual(
        events,
        [
            base.ServerEvent(base.AUDIO, audio=b"\x01\x00"),
            base.ServerEvent(base.AUDIO, audio=b"\x02\x00"),
            base.ServerEvent(base.OUTPUT_TRANSCRIPT, text="Hello "),
            base.ServerEvent(base.OUTPUT_TRANSCRIPT, text="world"),
            base.ServerEvent(base.INPUT_TRANSCRIPT, text="What is this?"),
            base.ServerEvent(base.INTERRUPTED),
            base.ServerEvent(
                base.USAGE,
                data={
                    "provider": "openai",
                    "cumulative": False,
                    "model": "gpt-realtime-2.1",
                    "response_id": "resp_123",
                    "input_tokens": 789,
                    "output_tokens": 32,
                    "total_tokens": 821,
                    "input_text_tokens": 200,
                    "input_audio_tokens": 476,
                    "input_image_tokens": 113,
                    "cached_input_tokens": 640,
                    "cached_input_text_tokens": 156,
                    "cached_input_audio_tokens": 384,
                    "cached_input_image_tokens": 100,
                    "output_text_tokens": 9,
                    "output_audio_tokens": 23,
                },
            ),
            base.ServerEvent(base.TURN_COMPLETE),
        ],
    )

  def test_omits_absent_usage_breakdown_fields(self):
    events = list(
        openai_realtime.events_from_payload({
            "type": "response.done",
            "response": {
                "status": "completed",
                "usage": {"input_tokens": 50, "output_tokens": 10},
            },
        })
    )
    self.assertEqual(
        events,
        [
            base.ServerEvent(
                base.USAGE,
                data={
                    "provider": "openai",
                    "cumulative": False,
                    "input_tokens": 50,
                    "output_tokens": 10,
                },
            ),
            base.ServerEvent(base.TURN_COMPLETE),
        ],
    )

  def test_deducts_overlapping_reasoning_tokens_from_output_text(self):
    # Matches live gpt-realtime-2.1 response.done where text_tokens (28)
    # already includes reasoning_tokens (10): 28 + 46 == 74 == output_tokens.
    events = list(
        openai_realtime.events_from_payload(
            {
                "type": "response.done",
                "response": {
                    "id": "resp_live",
                    "status": "completed",
                    "usage": {
                        "total_tokens": 340,
                        "input_tokens": 266,
                        "output_tokens": 74,
                        "input_token_details": {
                            "text_tokens": 50,
                            "audio_tokens": 22,
                            "image_tokens": 194,
                        },
                        "output_token_details": {
                            "text_tokens": 28,
                            "audio_tokens": 46,
                            "reasoning_tokens": 10,
                        },
                    },
                },
            },
            model="gpt-realtime-2.1",
        )
    )
    self.assertEqual(
        events[0],
        base.ServerEvent(
            base.USAGE,
            data={
                "provider": "openai",
                "cumulative": False,
                "model": "gpt-realtime-2.1",
                "response_id": "resp_live",
                "input_tokens": 266,
                "output_tokens": 74,
                "total_tokens": 340,
                "input_text_tokens": 50,
                "input_audio_tokens": 22,
                "input_image_tokens": 194,
                "output_text_tokens": 18,
                "output_audio_tokens": 46,
                "output_reasoning_tokens": 10,
            },
        ),
    )

  def test_keeps_disjoint_reasoning_tokens_unchanged(self):
    # When text + audio + reasoning == output_tokens, do not subtract.
    events = list(
        openai_realtime.events_from_payload({
            "type": "response.done",
            "response": {
                "status": "completed",
                "usage": {
                    "output_tokens": 84,
                    "output_token_details": {
                        "text_tokens": 28,
                        "audio_tokens": 46,
                        "reasoning_tokens": 10,
                    },
                },
            },
        })
    )
    self.assertEqual(
        events[0],
        base.ServerEvent(
            base.USAGE,
            data={
                "provider": "openai",
                "cumulative": False,
                "output_tokens": 84,
                "output_text_tokens": 28,
                "output_audio_tokens": 46,
                "output_reasoning_tokens": 10,
            },
        ),
    )

  @parameterized.named_parameters(
      ("bad_base64", "!!!not-base64!!!", "Invalid base64"),
      ("odd_pcm", _b64(b"\x01\x02\x03"), "even byte length"),
  )
  def test_invalid_audio_delta_raises_value_error(
      self, delta: str, error_regex: str
  ):
    with self.assertRaisesRegex(ValueError, error_regex):
      list(
          openai_realtime.events_from_payload(
              {"type": "response.output_audio.delta", "delta": delta}
          )
      )

  def test_benign_error_is_ignored(self):
    self.assertEmpty(
        list(
            openai_realtime.events_from_payload({
                "type": "error",
                "error": {
                    "code": "item_delete_invalid",
                    "message": "Item does not exist",
                },
            })
        )
    )

  @parameterized.named_parameters(
      ("rate_limit", {"code": "rate_limit_exceeded", "message": "slow down"}),
      ("server_error", {"type": "server_error", "message": "boom"}),
      ("session_expired", {"code": "session_expired", "message": "expired"}),
  )
  def test_transient_server_error_raises_connection_error(
      self, error: dict[str, str]
  ):
    with self.assertRaises(ConnectionError):
      list(
          openai_realtime.events_from_payload({"type": "error", "error": error})
      )

  @parameterized.named_parameters(
      ("beta_disabled", {"code": "beta_api_shape_disabled", "message": "beta"}),
      ("invalid_req", {"type": "invalid_request_error", "message": "bad"}),
  )
  def test_fatal_server_error_raises_runtime_error(self, error: dict[str, str]):
    with self.assertRaises(RuntimeError):
      list(
          openai_realtime.events_from_payload({"type": "error", "error": error})
      )

  def test_failed_response_done_emits_usage_then_raises(self):
    gen = openai_realtime.events_from_payload({
        "type": "response.done",
        "response": {
            "id": "resp_err",
            "status": "failed",
            "status_details": {
                "error": {"code": "rate_limit_exceeded", "message": "429"}
            },
            "usage": {"input_tokens": 12},
        },
    })
    first = next(gen)
    self.assertEqual(first.kind, base.USAGE)
    with self.assertRaises(ConnectionError):
      next(gen)


class OpenAISessionTest(parameterized.TestCase):

  def test_streams_resampled_audio_and_sliding_window_image_truncation(self):
    ws = _FakeWebSocket([
        {"type": "conversation.item.created", "item": {"id": "user_turn_1"}},
        {"type": "conversation.item.deleted", "item_id": "img_000003"},
        json.dumps({"type": "response.done", "response": {}}).encode("utf-8"),
    ])
    calls: list[dict[str, Any]] = []
    client = openai_realtime.OpenAIRealtimeClient(
        api_key="sk-test",
        max_image_history=3,
        connect_fn=_make_connect_fn([ws], calls),
    )

    async def exercise():
      async with client.connect() as session:
        await session.send_audio(b"\x10\x00" * 1024, 16000)
        for i in range(5):
          await session.send_frame(f"jpeg-{i}".encode("ascii"))
        await session.end_audio()
        events = [ev async for ev in session.receive()]
        # After server deleted img_000003, active ids are [img_000004,
        # img_000005], so sending one more frame stays at length 3 without a
        # redundant delete.
        await session.send_frame(b"jpeg-5")
        return events

    events = asyncio.run(exercise())

    self.assertLen(calls, 1)
    self.assertNotIn(
        "openai-beta", {k.lower() for k in calls[0]["additional_headers"]}
    )
    sent = ws.sent
    self.assertEqual(sent[0]["type"], "session.update")
    self.assertEqual(sent[0]["session"]["type"], "realtime")

    # Audio chunk resampled from 1024 samples (16 kHz) to 1536 samples (24 kHz).
    self.assertEqual(sent[1]["type"], "input_audio_buffer.append")
    self.assertLen(base64.b64decode(sent[1]["audio"]), 1536 * 2)

    creates = [m for m in sent if m["type"] == "conversation.item.create"]
    deletes = [m for m in sent if m["type"] == "conversation.item.delete"]
    self.assertLen(creates, 6)
    self.assertEqual(
        creates[0]["item"],
        {
            "id": "img_000001",
            "type": "message",
            "role": "user",
            "content": [{
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{_b64(b'jpeg-0')}",
            }],
        },
    )
    self.assertTrue(all(len(c["item"]["id"]) <= 32 for c in creates))
    # Only the two oldest image items were deleted; never conversational turns.
    self.assertEqual(
        [d["item_id"] for d in deletes], ["img_000001", "img_000002"]
    )
    # Never force turns.
    sent_types = [m["type"] for m in sent]
    self.assertNotIn("response.create", sent_types)
    self.assertNotIn("input_audio_buffer.commit", sent_types)
    self.assertEqual(events, [base.ServerEvent(base.TURN_COMPLETE)])

  def test_none_max_image_history_disables_truncation(self):
    ws = _FakeWebSocket()
    client = openai_realtime.OpenAIRealtimeClient(
        api_key="sk-test",
        max_image_history=None,
        connect_fn=_make_connect_fn([ws], []),
    )

    async def exercise():
      async with client.connect() as session:
        for i in range(4):
          await session.send_frame(f"f{i}".encode("ascii"))

    asyncio.run(exercise())
    self.assertEmpty(
        [m for m in ws.sent if m["type"] == "conversation.item.delete"]
    )

  @parameterized.named_parameters(
      (
          "ws_1000",
          ws_exceptions.ConnectionClosed(ws_frames.Close(1000, "ok"), None),
      ),
      (
          "ws_1006",
          ws_exceptions.ConnectionClosed(ws_frames.Close(1006, "drop"), None),
      ),
      ("ws_none", ws_exceptions.ConnectionClosed(None, None)),
      ("http_429", ws_exceptions.InvalidStatus(_http_response(429))),
      ("http_502", ws_exceptions.InvalidStatus(_http_response(502))),
  )
  def test_transient_transport_errors_translate_to_connection_error(
      self, err: Exception
  ):
    client = openai_realtime.OpenAIRealtimeClient(
        api_key="sk-test",
        connect_fn=_make_connect_fn([err], []),
    )

    async def open_only():
      async with client.connect():
        pass

    with self.assertRaises(ConnectionError):
      asyncio.run(open_only())

  @parameterized.named_parameters(
      (
          "ws_1008",
          ws_exceptions.ConnectionClosed(ws_frames.Close(1008, "policy"), None),
      ),
      ("http_401", ws_exceptions.InvalidStatus(_http_response(401))),
  )
  def test_fatal_transport_errors_propagate(self, err: Exception):
    ws = _FakeWebSocket([err])
    client = openai_realtime.OpenAIRealtimeClient(
        api_key="sk-test",
        connect_fn=_make_connect_fn([ws], []),
    )

    async def recv_one():
      async with client.connect() as session:
        await session.receive().__anext__()

    with self.assertRaises(type(err)):
      asyncio.run(recv_one())

  def test_run_tape_records_audio_usage_and_retries_on_drop(self):
    root = self.create_tempdir().full_path
    tape = schemas.Tape(
        tape_id="t1", tape_dir="/unused", duration_s=0.2, expectations=()
    )
    tone = (800).to_bytes(2, "little", signed=True) * 4800  # 0.2 s at 24 kHz.
    first_ws = _FakeWebSocket([
        ws_exceptions.ConnectionClosed(ws_frames.Close(1011, "restart"), None),
    ])
    second_ws = _FakeWebSocket(
        [
            {"type": "response.output_audio.delta", "delta": _b64(tone)},
            {"type": "response.output_audio_transcript.delta", "delta": "Red."},
            {
                "type": "response.done",
                "response": {
                    "id": "r1",
                    "status": "completed",
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 20,
                        "total_tokens": 120,
                    },
                },
            },
        ],
        stay_open=True,
    )
    client = openai_realtime.OpenAIRealtimeClient(
        base_url="ws://127.0.0.1:9600/v1/realtime",
        max_image_history=2,
        connect_fn=_make_connect_fn([first_ws, second_ws], []),
    )
    media = media_lib.Media(
        audio_chunks=[b"\x00\x00" * 1024, b"\x00\x00" * 1024],
        sample_rate=16000,
        chunk_samples=1024,
        frames=[
            media_lib.Frame(0.0, b"\xff\xd8a\xff\xd9"),
            media_lib.Frame(0.05, b"\xff\xd8b\xff\xd9"),
            media_lib.Frame(0.1, b"\xff\xd8c\xff\xd9"),
        ],
    )
    rollout_dir = os.path.join(root, "rollouts", "t1")
    result = asyncio.run(
        inference.run_tape(
            tape, client, rollout_dir, media=media, speed=_TEST_SPEED
        )
    )

    self.assertEqual(
        result, inference.TapeResult("t1", "completed", sessions=1)
    )
    self.assertEmpty(validation.rollout_dir_errors(rollout_dir))
    wav_info = audio_io.read_wav_info(os.path.join(rollout_dir, "output.wav"))
    self.assertEqual(wav_info.sample_rate, 24000)
    with open(
        os.path.join(rollout_dir, schemas.EVENTS_FILENAME), encoding="utf-8"
    ) as f:
      events = [json.loads(line) for line in f]
    usage_events = [e for e in events if e.get("type") == "usage"]
    self.assertLen(usage_events, 1)
    self.assertEqual(usage_events[0]["provider"], "openai")
    self.assertEqual(usage_events[0]["input_tokens"], 100)
    self.assertEqual(usage_events[0]["output_tokens"], 20)
    self.assertFalse(usage_events[0]["cumulative"])
    self.assertNotIn("response.create", [m["type"] for m in second_ws.sent])
    self.assertEqual(
        [
            m["item_id"]
            for m in second_ws.sent
            if m["type"] == "conversation.item.delete"
        ],
        ["img_000001"],
    )

  @parameterized.named_parameters(
      ("hostless_port", "ws://:9600/v1/realtime"),
      ("hostless_userinfo", "ws://user:secret@/v1/realtime"),
      ("bad_port", "ws://example.com:notaport/v1?token=supersecret"),
      ("port_out_of_range", "ws://example.com:99999/v1?token=supersecret"),
      ("with_fragment", "wss://api.openai.com/v1/realtime?token=supersecret#f"),
  )
  def test_invalid_base_url_rejected_without_leaking_secrets(
      self, bad_url: str
  ):
    with self.assertRaises(ValueError) as ctx:
      openai_realtime.OpenAIRealtimeClient(api_key="sk-test", base_url=bad_url)
    self.assertNotIn("secret", str(ctx.exception))

  def test_whitespace_env_base_url_falls_back_to_default(self):
    with mock.patch.dict(
        os.environ,
        {"OPENAI_API_KEY": "sk-test", "OPENAI_REALTIME_URL": "   "},
        clear=True,
    ):
      client = openai_realtime.OpenAIRealtimeClient()
    self.assertEqual(
        client.describe()["base_url"], openai_realtime.DEFAULT_BASE_URL
    )

  def test_describe_redacts_userinfo_and_brackets_ipv6(self):
    client = openai_realtime.OpenAIRealtimeClient(
        api_key="sk-test",
        base_url="ws://user:pw@[::1]:9600/v1/realtime?token=secret",
    )
    self.assertEqual(
        client.describe()["base_url"], "ws://[::1]:9600/v1/realtime"
    )

  @parameterized.named_parameters(
      ("http_408", ws_exceptions.InvalidStatus(_http_response(408))),
      ("invalid_message", ws_exceptions.InvalidMessage("truncated upgrade")),
  )
  def test_additional_transient_handshake_errors_become_connection_error(
      self, err: Exception
  ):
    client = openai_realtime.OpenAIRealtimeClient(
        api_key="sk-test", connect_fn=_make_connect_fn([err], [])
    )

    async def open_only():
      async with client.connect():
        pass

    with self.assertRaises(ConnectionError):
      asyncio.run(open_only())

  def test_invalid_uri_error_redacts_query_and_userinfo(self):
    err = ws_exceptions.InvalidURI(
        "wss://user:pw@example.com/v1?token=supersecret", "bad host"
    )
    client = openai_realtime.OpenAIRealtimeClient(
        api_key="sk-test", connect_fn=_make_connect_fn([err], [])
    )

    async def open_only():
      async with client.connect():
        pass

    with self.assertRaises(ValueError) as ctx:
      asyncio.run(open_only())
    self.assertNotIn("supersecret", str(ctx.exception))
    self.assertNotIn("pw", str(ctx.exception))

  def test_send_errors_during_connect_audio_and_frame_translate(self):
    err = ws_exceptions.ConnectionClosed(ws_frames.Close(1011, "drop"), None)
    ws_connect = _FakeWebSocket(send_error=err)
    client_connect = openai_realtime.OpenAIRealtimeClient(
        api_key="sk-test", connect_fn=_make_connect_fn([ws_connect], [])
    )

    async def open_only():
      async with client_connect.connect():
        pass

    with self.assertRaises(ConnectionError):
      asyncio.run(open_only())

    ws_stream = _FakeWebSocket()
    client_stream = openai_realtime.OpenAIRealtimeClient(
        api_key="sk-test", connect_fn=_make_connect_fn([ws_stream], [])
    )

    async def send_after_connect(send_video: bool):
      async with client_stream.connect() as session:
        ws_stream._send_error = err
        if send_video:
          await session.send_frame(b"\xff\xd8a\xff\xd9")
        else:
          await session.send_audio(b"\x00\x00" * 16, 16000)

    with self.assertRaises(ConnectionError):
      asyncio.run(send_after_connect(False))
    ws_stream2 = _FakeWebSocket()
    client_stream2 = openai_realtime.OpenAIRealtimeClient(
        api_key="sk-test", connect_fn=_make_connect_fn([ws_stream2], [])
    )

    async def send_frame_fail():
      async with client_stream2.connect() as session:
        ws_stream2._send_error = err
        await session.send_frame(b"\xff\xd8a\xff\xd9")

    with self.assertRaises(ConnectionError):
      asyncio.run(send_frame_fail())

  @parameterized.named_parameters(
      ("malformed_json", "{not-json"),
      ("non_utf8_bytes", b"\xff\xfe"),
  )
  def test_receive_rejects_malformed_frames(self, raw_frame: str | bytes):
    ws = _FakeWebSocket([raw_frame])
    client = openai_realtime.OpenAIRealtimeClient(
        api_key="sk-test", connect_fn=_make_connect_fn([ws], [])
    )

    async def recv_one():
      async with client.connect() as session:
        await session.receive().__anext__()

    with self.assertRaises(ValueError):
      asyncio.run(recv_one())

  def test_usage_ignores_bool_and_negative_counts(self):
    events = list(
        openai_realtime.events_from_payload({
            "type": "response.done",
            "response": {
                "status": "completed",
                "usage": {
                    "input_tokens": True,
                    "output_tokens": -5,
                    "total_tokens": False,
                },
            },
        })
    )
    self.assertEqual(events, [base.ServerEvent(base.TURN_COMPLETE)])

  def test_image_detail_and_truncation_retention_ratio(self):
    ws = _FakeWebSocket()
    client = openai_realtime.OpenAIRealtimeClient(
        api_key="sk-test",
        image_detail="LOW",
        truncation_retention_ratio=0.8,
        connect_fn=_make_connect_fn([ws], []),
    )

    async def exercise():
      async with client.connect() as session:
        await session.send_frame(b"jpeg-0")

    asyncio.run(exercise())

    self.assertEqual(
        client.session_update_payload()["session"]["truncation"],
        {"type": "retention_ratio", "retention_ratio": 0.8},
    )
    creates = [m for m in ws.sent if m["type"] == "conversation.item.create"]
    self.assertEqual(creates[0]["item"]["content"][0]["detail"], "low")
    desc = client.describe()
    self.assertEqual(desc["image_detail"], "low")
    self.assertEqual(desc["truncation_retention_ratio"], 0.8)

    default_desc = openai_realtime.OpenAIRealtimeClient(
        api_key="sk-test"
    ).describe()
    self.assertNotIn("image_detail", default_desc)
    self.assertNotIn("truncation_retention_ratio", default_desc)

  @parameterized.named_parameters(
      ("bad_detail", "medium", None, "image_detail"),
      ("empty_detail", "  ", None, "image_detail"),
      ("zero_ratio", None, 0.0, "truncation_retention_ratio"),
      ("neg_ratio", None, -0.2, "truncation_retention_ratio"),
      ("gt_one_ratio", None, 1.1, "truncation_retention_ratio"),
      ("nan_ratio", None, float("nan"), "truncation_retention_ratio"),
      ("inf_ratio", None, float("inf"), "truncation_retention_ratio"),
      ("bool_ratio", None, True, "truncation_retention_ratio"),
  )
  def test_invalid_image_detail_or_retention_ratio_raises(
      self,
      image_detail: str | None,
      ratio: Any,
      error_regex: str,
  ):
    with self.assertRaisesRegex(ValueError, error_regex):
      openai_realtime.OpenAIRealtimeClient(
          api_key="sk-test",
          image_detail=image_detail,
          truncation_retention_ratio=ratio,
      )


if __name__ == "__main__":
  absltest.main()
