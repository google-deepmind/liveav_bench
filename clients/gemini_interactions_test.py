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

"""Hermetic unit tests for the Gemini Live Interactions WebSocket client."""

from __future__ import annotations

import array
import asyncio
import base64
import collections
from collections.abc import Sequence
import contextlib
import json
import os
import sys
import time
from typing import Any
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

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

  from liveav_bench.clients import gemini_interactions
except ImportError as _import_err:
  raise unittest.SkipTest(
      f"Optional WebSocket dependency not installed: {_import_err}"
  ) from _import_err
# pylint: enable=g-import-not-at-top

_TEST_SPEED = 0.5  # 5 * 64 ms = 0.64 s wall clock; ample margin under coverage.


def _b64(data: bytes) -> str:
  return base64.b64encode(data).decode("ascii")


def _pcm16_const(amplitude: int, n_samples: int = 128) -> bytes:
  samples: array.array[int] = array.array("h", [amplitude] * n_samples)
  if sys.byteorder == "big":
    samples.byteswap()
  return samples.tobytes()


class _FakeWebSocket:
  """In-process fake WebSocket supporting both `recv()` and `async for`."""

  def __init__(
      self,
      incoming: Sequence[dict[str, Any] | bytes | str | Exception] = (),
      *,
      stay_open: bool = False,
      auto_complete: bool = True,
      wait_drain_after_audio: int | None = None,
  ):
    self._incoming: collections.deque[Any] = collections.deque(incoming)
    self._stay_open = stay_open
    self._auto_complete = auto_complete
    self._wait_drain_after_audio = wait_drain_after_audio
    self._audio_sent = 0
    self._ready = asyncio.Event()
    if self._incoming:
      self._ready.set()
    self._drained = asyncio.Event()
    self.sent_raw: list[str] = []

  @property
  def sent(self) -> list[dict[str, Any]]:
    """Decoded JSON messages sent on this socket."""
    return [json.loads(msg) for msg in self.sent_raw]

  async def send(self, data: str) -> None:
    event_type = (
        json.loads(data).get("event_type")
        if self._auto_complete or self._wait_drain_after_audio is not None
        else None
    )
    if (
        self._wait_drain_after_audio is not None
        and event_type == "input.audio.append"
        and self._audio_sent >= self._wait_drain_after_audio
    ):
      await self._drained.wait()
    self.sent_raw.append(data)
    if event_type == "input.audio.append":
      self._audio_sent += 1
    if self._auto_complete and event_type == "interaction.complete":
      self._incoming.append({"event_type": "interaction.completed"})
      self._ready.set()

  async def recv(self) -> Any:
    while not self._incoming:
      if not self._stay_open:
        raise ws_exceptions.ConnectionClosedOK(ws_frames.Close(1000, ""), None)
      self._ready.clear()
      await self._ready.wait()
    item = self._incoming.popleft()
    if isinstance(item, Exception):
      raise item
    return item if isinstance(item, (bytes, str)) else json.dumps(item)

  def __aiter__(self):
    return self._iter()

  async def _iter(self):
    while True:
      while not self._incoming:
        self._drained.set()
        if not self._stay_open:
          return
        self._ready.clear()
        await self._ready.wait()
      item = self._incoming.popleft()
      if isinstance(item, Exception):
        raise item
      yield item if isinstance(item, (bytes, str)) else json.dumps(item)


def _make_connect_fn(
    sockets: Sequence[_FakeWebSocket | Exception],
    calls: list[dict[str, Any]],
):
  pending = collections.deque(sockets)

  @contextlib.asynccontextmanager
  async def fake_connect(uri: str, **kwargs: Any):
    calls.append({"uri": uri, **kwargs})
    item = pending.popleft()
    if isinstance(item, Exception):
      raise item
    yield item

  return fake_connect


class GeminiInteractionsClientConfigTest(parameterized.TestCase):

  def test_defaults_and_payloads(self):
    client = gemini_interactions.GeminiInteractionsClient(
        api_key="test-key",
        system_instruction="Be concise.",
        thinking_level="LOW",
        voice="Kore",
        base_url="wss://example.com/v1beta/interactions/live?token=secret",
    )
    self.assertTrue(client.stream_tail_silence)
    self.assertEqual(client.request_headers(), {"x-goog-api-key": "test-key"})
    self.assertEqual(
        client.create_payload(),
        {
            "event_type": "interaction.create",
            "model": "models/gemini-live-duplex-1",
            "store": False,
            "system_instruction": "Be concise.",
            "generation_config": {
                "thinking_level": "low",
                "speech_config": [{"voice": "Kore"}],
            },
        },
    )
    self.assertEqual(
        client.connect_payload("ix-1"),
        {"event_type": "interaction.connect", "id": "ix-1"},
    )
    self.assertEqual(
        client.describe()["base_url"],
        "wss://example.com/v1beta/interactions/live",
    )

  def test_omits_generation_config_when_unset_and_keeps_models_prefix(self):
    with mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "g-key"}, clear=True):
      client = gemini_interactions.GeminiInteractionsClient(
          model="models/gemini-live-duplex-1"
      )
    self.assertEqual(
        client.create_payload(),
        {
            "event_type": "interaction.create",
            "model": "models/gemini-live-duplex-1",
            "store": False,
        },
    )
    self.assertEqual(client.request_headers(), {"x-goog-api-key": "g-key"})

  def test_loopback_allows_missing_api_key(self):
    with mock.patch.dict(os.environ, clear=True):
      client = gemini_interactions.GeminiInteractionsClient(
          base_url="ws://127.0.0.1:9000/v1beta/interactions/live"
      )
    self.assertEqual(client.request_headers(), {})

  @parameterized.named_parameters(
      ("empty_model", {"model": "   ", "api_key": "k"}),
      ("bare_models_prefix", {"model": "models/", "api_key": "k"}),
      ("bad_thinking", {"thinking_level": "turbo", "api_key": "k"}),
      ("missing_key", {}),
      ("blank_key_overrides_env", {"api_key": ""}),
      ("bad_scheme", {"base_url": "https://example.com", "api_key": "k"}),
      ("nan_gate", {"silence_dbfs_gate": float("nan"), "api_key": "k"}),
      ("bool_gate", {"silence_dbfs_gate": True, "api_key": "k"}),
      ("zero_timeout", {"setup_timeout_s": 0.0, "api_key": "k"}),
  )
  def test_rejects_invalid_init_args(self, kwargs: dict[str, Any]):
    blank_key = "api_key" in kwargs and not kwargs["api_key"]
    env = {"GEMINI_API_KEY": "env-key"} if blank_key else {}
    with mock.patch.dict(os.environ, env, clear=True):
      with self.assertRaises(ValueError):
        gemini_interactions.GeminiInteractionsClient(**kwargs)


class GeminiInteractionsSessionTest(parameterized.TestCase):

  def test_handshake_batched_events_gating_transcripts_and_usage(self):
    soft = _pcm16_const(10)  # ~-70 dBFS, dropped below -60 dBFS.
    loud = _pcm16_const(2000)  # ~-24 dBFS, kept.
    ws = _FakeWebSocket([
        {
            "events": [
                {"event_type": "interaction.created", "interaction_id": "ix-9"},
                {
                    "event_type": "output.audio.start",
                    "mime_type": "audio/pcm;rate=24000",
                },
            ]
        },
        {"event_type": "output.audio.append", "data": _b64(soft)},
        {
            "event_type": "output.audio.append",
            "mime_type": "audio/pcm;rate=24000",
            "data": _b64(loud),
        },
        {
            "event_type": "output.transcript.start",
            "transcript_id": "u1",
            "source": "user",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "u1",
            "transcription_type": "interim",
            "text": "he",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "u1",
            "transcription_type": "final",
            "text": "hello",
        },
        {"event_type": "output.transcript.stop", "transcript_id": "u1"},
        {
            "event_type": "output.transcript.start",
            "transcript_id": "m1",
            "source": "model",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "m1",
            "text": "hi there",
        },
        {"event_type": "output.interrupted"},
        {
            "event_type": "interaction.status_update",
            "status": "in_progress",
            "usage": {
                "total_audio_seconds": 5,
                "total_audio_video_seconds": 10,
                "total_standby_seconds": 0,
            },
        },
        {
            "event_type": "usage_update",
            "total_input_tokens": 12,
            "total_output_tokens": 4,
            "output_tokens_by_modality": [
                {"modality": "AUDIO", "tokens": 4},
                {"modality": "IMAGE", "tokens": 99},
            ],
        },
        {
            "event_type": "interaction.completed",
            "usage": {
                "total_input_tokens": 100,
                "total_output_tokens": 20,
                "total_thought_tokens": 5,
                "total_tokens": 120,
                "input_tokens_by_modality": [
                    {"modality": "TEXT", "tokens": 100}
                ],
            },
        },
    ])
    calls: list[dict[str, Any]] = []
    client = gemini_interactions.GeminiInteractionsClient(
        api_key="k",
        setup_timeout_s=7.0,
        connect_fn=_make_connect_fn([ws], calls),
    )

    async def _run():
      async with client.connect() as session:
        await session.send_audio(_pcm16_const(100, 16), 16000)
        await session.send_frame(b"\xff\xd8jpg")
        await session.end_audio()  # No-op when full_duplex=True.
        return [ev async for ev in session.receive()]

    events = asyncio.run(_run())
    self.assertEqual(
        calls[0],
        {
            "uri": gemini_interactions.DEFAULT_BASE_URL,
            "additional_headers": {"x-goog-api-key": "k"},
            "max_size": 64 * 1024 * 1024,
            "open_timeout": 7.0,
        },
    )
    self.assertEqual(
        [ev.kind for ev in events],
        [
            base.RESUMPTION_HANDLE,
            base.AUDIO,
            base.INPUT_TRANSCRIPT,
            base.OUTPUT_TRANSCRIPT,
            base.INTERRUPTED,
            base.USAGE,
            base.USAGE,
            base.USAGE,
        ],
    )
    self.assertEqual(events[0].text, "ix-9")
    self.assertEqual(events[1].audio, loud)
    self.assertEqual(events[2].text, "hello")
    self.assertEqual(events[3].text, "hi there")
    self.assertEqual(
        events[5].data,
        {
            "provider": "gemini",
            "model": "gemini-live-duplex-1",
            "cumulative": True,
            "total_audio_seconds": 5,
            "total_audio_video_seconds": 10,
            "total_standby_seconds": 0,
        },
    )
    self.assertEqual(
        events[6].data,
        {
            "provider": "gemini",
            "model": "gemini-live-duplex-1",
            "cumulative": False,
            "input_tokens": 12,
            "output_tokens": 4,
            "output_audio_tokens": 4,
        },
    )
    self.assertEqual(
        events[7].data,
        {
            "provider": "gemini",
            "model": "gemini-live-duplex-1",
            "cumulative": True,
            "input_tokens": 100,
            "output_tokens": 25,
            "total_tokens": 125,
            "output_reasoning_tokens": 5,
            "input_text_tokens": 100,
        },
    )
    self.assertEqual(
        [m["event_type"] for m in ws.sent],
        ["interaction.create", "input.audio.append", "input.video.append"],
    )

  def test_gate_disabled_and_low_gate_and_half_duplex_idle(self):
    tiny = _pcm16_const(2)  # ~-84.3 dBFS.
    ws_none = _FakeWebSocket([
        {"event_type": "interaction.created", "interaction_id": "ix-2"},
        {"event_type": "output.audio.append", "data": _b64(tiny)},
        {"event_type": "interaction.status_update", "status": "idle"},
    ])
    client_none = gemini_interactions.GeminiInteractionsClient(
        api_key="k",
        full_duplex=False,
        silence_dbfs_gate=-90.0,
        connect_fn=_make_connect_fn([ws_none], []),
    )
    self.assertFalse(client_none.stream_tail_silence)

    async def _run():
      async with client_none.connect() as session:
        await session.send_audio(_pcm16_const(5, 8), 8000)
        await session.end_audio()
        return [ev async for ev in session.receive()]

    events = asyncio.run(_run())
    self.assertEqual(
        [ev.kind for ev in events],
        [base.RESUMPTION_HANDLE, base.AUDIO, base.TURN_COMPLETE],
    )
    self.assertEqual(events[1].audio, tiny)
    self.assertEqual(
        [m["event_type"] for m in ws_none.sent],
        [
            "interaction.create",
            "input.audio.append",
            "input.audio.stop",
            "interaction.complete",
        ],
    )
    self.assertLen(base64.b64decode(ws_none.sent[1]["data"]), 32)

  def test_close_falls_back_to_cancel_on_drain_timeout_and_abort(self):
    stalled = _FakeWebSocket(
        [{"event_type": "interaction.created", "interaction_id": "ix-s"}],
        stay_open=True,
        auto_complete=False,
    )
    aborted = _FakeWebSocket(
        [{"event_type": "interaction.created", "interaction_id": "ix-a"}],
        stay_open=True,
    )
    client = gemini_interactions.GeminiInteractionsClient(
        api_key="k", connect_fn=_make_connect_fn([stalled, aborted], [])
    )

    async def _close_stalled():
      async with client.connect():
        pass

    async def _abort_session():
      async with client.connect():
        raise ValueError("boom")

    with mock.patch.object(gemini_interactions, "_CLOSE_TIMEOUT_S", 0.05):
      asyncio.run(_close_stalled())
      with self.assertRaises(ValueError):
        asyncio.run(_abort_session())

    self.assertEqual(
        [m["event_type"] for m in stalled.sent],
        ["interaction.create", "interaction.complete", "interaction.cancel"],
    )
    self.assertEqual(
        [m["event_type"] for m in aborted.sent],
        ["interaction.create", "interaction.cancel"],
    )

  def test_setup_timeout_cancels_and_early_completed_retries(self):
    hung_ws = _FakeWebSocket([], stay_open=True)
    early_ws = _FakeWebSocket([{"event_type": "interaction.completed"}])
    retry_exc = ws_exceptions.InvalidStatus(
        ws_http11.Response(503, "unavailable", ws_datastructures.Headers())
    )
    fatal_http = ws_exceptions.InvalidStatus(
        ws_http11.Response(401, "unauthorized", ws_datastructures.Headers())
    )
    client = gemini_interactions.GeminiInteractionsClient(
        api_key="k",
        setup_timeout_s=0.05,
        connect_fn=_make_connect_fn(
            [hung_ws, early_ws, retry_exc, fatal_http], []
        ),
    )

    async def _open(handle=None):
      async with client.connect(handle):
        pass

    with self.assertRaises(ValueError):
      asyncio.run(_open("   "))
    with self.assertRaises(asyncio.TimeoutError):
      asyncio.run(_open())
    self.assertEqual(
        [m["event_type"] for m in hung_ws.sent],
        ["interaction.create", "interaction.cancel"],
    )
    with self.assertRaises(ConnectionError):
      asyncio.run(_open())
    with self.assertRaises(ConnectionError):
      asyncio.run(_open())
    with self.assertRaises(ws_exceptions.InvalidStatus):
      asyncio.run(_open())

  @parameterized.named_parameters(
      ("authentication", "authentication", RuntimeError),
      ("payment_required", "payment_required", RuntimeError),
      ("parameter_unknown", "parameter_unknown", RuntimeError),
      ("safety", "safety", RuntimeError),
      ("unknown_empty", "", RuntimeError),
      ("rate_limit", "rate_limit_exceeded", ConnectionError),
      ("service_unavailable", "service_unavailable", ConnectionError),
      ("api_error", "api_error", ConnectionError),
  )
  def test_error_code_allowlist_classification(self, code: str, exc_type: Any):
    ws = _FakeWebSocket(
        [{"event_type": "error", "error": {"code": code, "message": "detail"}}]
    )
    client = gemini_interactions.GeminiInteractionsClient(
        api_key="k", connect_fn=_make_connect_fn([ws], [])
    )

    async def _open():
      async with client.connect():
        pass

    with self.assertRaises(exc_type):
      asyncio.run(_open())

  def test_cancelled_and_failed_status_yield_usage_before_raising(self):
    ws_cancel = _FakeWebSocket([
        {"event_type": "interaction.created", "interaction_id": "ix-c"},
        {
            "event_type": "interaction.cancelled",
            "usage": {"total_audio_seconds": 3},
        },
    ])
    ws_fail = _FakeWebSocket([
        {"event_type": "interaction.created", "interaction_id": "ix-f"},
        {
            "event_type": "interaction.status_update",
            "status": "failed",
            "usage": {"total_audio_seconds": 4},
        },
    ])
    client = gemini_interactions.GeminiInteractionsClient(
        api_key="k", connect_fn=_make_connect_fn([ws_cancel, ws_fail], [])
    )
    async def _drain(out: list[base.ServerEvent]) -> None:
      async with client.connect() as session:
        async for ev in session.receive():
          out.append(ev)

    for expected_sec in (3, 4):
      seen: list[base.ServerEvent] = []
      with self.assertRaises(RuntimeError):
        asyncio.run(_drain(seen))
      self.assertEqual(seen[-1].kind, base.USAGE)
      self.assertIsNotNone(seen[-1].data)
      self.assertEqual(seen[-1].data["total_audio_seconds"], expected_sec)

  @parameterized.named_parameters(
      ("wrong_rate", "audio/pcm;rate=16000"),
      ("non_string", 123),
      ("non_audio", "video/mp4"),
      ("blank", "   "),
  )
  def test_rejects_invalid_output_audio_start_mime_type(self, mime_type: Any):
    ws = _FakeWebSocket([
        {"event_type": "interaction.created", "interaction_id": "ix-3"},
        {"event_type": "output.audio.start", "mime_type": mime_type},
    ])
    client = gemini_interactions.GeminiInteractionsClient(
        api_key="k", connect_fn=_make_connect_fn([ws], [])
    )

    async def _run():
      async with client.connect() as session:
        async for _ in session.receive():
          pass

    with self.assertRaises(ValueError):
      asyncio.run(_run())

  def test_reconnect_after_audio_rotates_immediately_and_keeps_transcript_src(
      self,
  ):
    chunk_samples = 1024  # 64 ms @ 16 kHz.
    chunk_s = chunk_samples / 16000.0
    user_chunk = _pcm16_const(500, chunk_samples)
    media = media_lib.Media(
        audio_chunks=(user_chunk, user_chunk),
        sample_rate=16000,
        chunk_samples=chunk_samples,
        frames=(),
    )
    tape = schemas.Tape(
        tape_id="t1",
        tape_dir="",
        duration_s=2 * chunk_s,
        expectations=(),
    )
    ws1 = _FakeWebSocket(
        [
            {"event_type": "interaction.created", "interaction_id": "ix-rot"},
            {
                "event_type": "output.audio.append",
                "data": _b64(_pcm16_const(800)),
            },
            {
                "event_type": "output.transcript.start",
                "transcript_id": "m_span",
                "source": "model",
            },
            {"event_type": "interaction.requires_reconnection"},
        ],
        stay_open=True,
        wait_drain_after_audio=1,
    )
    ws2 = _FakeWebSocket(
        [
            {"event_type": "interaction.connected"},
            {
                "event_type": "output.transcript.delta",
                "transcript_id": "m_span",
                "text": "resumed",
            },
        ],
        stay_open=True,
        wait_drain_after_audio=0,
    )
    client = gemini_interactions.GeminiInteractionsClient(
        api_key="k",
        connect_fn=_make_connect_fn([ws1, ws2], []),
        setup_timeout_s=2.0,
    )
    out_dir = self.create_tempdir().full_path
    t0 = time.monotonic()
    with (
        mock.patch.object(schemas, "TAIL_S", 3 * chunk_s),
        mock.patch.object(inference, "GO_AWAY_GRACE_S", 10.0),
    ):
      result = asyncio.run(
          inference.run_tape(
              tape, client, out_dir, media=media, video=False, speed=_TEST_SPEED
          )
      )
    self.assertLess(time.monotonic() - t0, 5.0)
    self.assertEqual(result.status, "completed")
    self.assertEqual(result.sessions, 2)
    self.assertEmpty(validation.rollout_dir_errors(out_dir))
    self.assertEqual(ws1.sent[-1]["event_type"], "interaction.disconnect")
    self.assertEqual(
        ws2.sent[0], {"event_type": "interaction.connect", "id": "ix-rot"}
    )
    self.assertEqual(ws2.sent[-1]["event_type"], "interaction.complete")
    with open(
        os.path.join(out_dir, schemas.EVENTS_FILENAME), "rt", encoding="utf-8"
    ) as f:
      events = [json.loads(line) for line in f]
    self.assertIn(
        "resumed",
        [e["text"] for e in events if e["type"] == "output_transcript"],
    )
    all_sent = ws1.sent + ws2.sent
    sent_audio = [
        base64.b64decode(m["data"])
        for m in all_sent
        if m["event_type"] == "input.audio.append"
    ]
    self.assertLen(sent_audio, 5)
    self.assertEqual(sent_audio[2:], [b"\x00" * len(user_chunk)] * 3)
    self.assertNotIn("input.audio.stop", [m["event_type"] for m in all_sent])


if __name__ == "__main__":
  absltest.main()
