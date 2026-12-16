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

"""Tests for streaming tapes to a live client, using the scripted mock."""

import asyncio
from collections.abc import AsyncIterator
import contextlib
import itertools
import json
import os
import time
from typing import Any
from unittest import mock as mock_lib

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import audio_io
from liveav_bench import dataset
from liveav_bench import inference
from liveav_bench import media as media_lib
from liveav_bench import schemas
from liveav_bench import validation
from liveav_bench.clients import base
from liveav_bench.clients import mock

# Moderate speed for timing-sensitive tests so scheduler jitter stays well
# inside assertion tolerances; faster speed for non-timing logic tests.
_SPEED = 10.0
_FAST_SPEED = 200.0
_DURATION_S = 2.0
_RATE = 1000  # User audio: 100-sample (0.1 s) chunks, 20 per tape.


def _tape(
    tape_id: str = "t1",
    tape_dir: str = "/unused",
    duration_s: float = _DURATION_S,
) -> schemas.Tape:
  return schemas.Tape(
      tape_id=tape_id,
      tape_dir=tape_dir,
      duration_s=duration_s,
      expectations=(),
  )


def _distinct_chunks(n: int = 20) -> list[bytes]:
  return [bytes([i + 1, 0]) * 100 for i in range(n)]


def _media(*, trailing_frame: bool = False) -> media_lib.Media:
  frames = [media_lib.Frame(0.0, b"jpeg0"), media_lib.Frame(1.0, b"jpeg1")]
  if trailing_frame:
    frames.append(media_lib.Frame(_DURATION_S + 0.1, b"jpeg2"))
  return media_lib.Media(
      audio_chunks=_distinct_chunks(),
      sample_rate=_RATE,
      chunk_samples=100,
      frames=frames,
  )


def _run(client: base.LiveClient, rollout_dir: str, **kwargs):
  kwargs.setdefault("media", _media())
  kwargs.setdefault("speed", _FAST_SPEED)
  tape = kwargs.pop("tape", _tape())
  return asyncio.run(inference.run_tape(tape, client, rollout_dir, **kwargs))


def _read_events(rollout_dir: str) -> list[dict[str, Any]]:
  with open(
      os.path.join(rollout_dir, schemas.EVENTS_FILENAME), encoding="utf-8"
  ) as f:
    return [json.loads(line) for line in f]


def _voiced_span_s(wav_path: str) -> tuple[float, float]:
  samples = audio_io.read_pcm16(wav_path)
  rate = audio_io.read_wav_info(wav_path).sample_rate
  voiced = [i for i, s in enumerate(samples) if s]
  return voiced[0] / rate, (voiced[-1] + 1) / rate


class _MinimalClient(base.LiveClient):
  """Exercises `LiveClient.describe()` default implementation."""

  name = "minimal"

  @contextlib.asynccontextmanager
  async def connect(
      self, resume_handle: str | None = None
  ) -> AsyncIterator[base.LiveSession]:
    del resume_handle
    raise ConnectionError("unused")
    yield  # pylint: disable=unreachable


class ClientContractsTest(parameterized.TestCase):

  def test_live_client_default_describe(self):
    self.assertEqual(_MinimalClient().describe(), {"client": "minimal"})

  def test_tone_generates_expected_pcm_samples(self):
    self.assertEqual(
        mock.tone(0.5, 10), (1000).to_bytes(2, "little", signed=True) * 5
    )

  def test_mock_client_describe_reports_script_count(self):
    client = mock.MockClient([[], []])
    self.assertEqual(client.describe(), {"client": "mock", "scripts": 2})

  def test_mock_client_rejects_empty_scripts(self):
    with self.assertRaisesRegex(ValueError, "scripts must not be empty"):
      mock.MockClient(scripts=())

  @parameterized.parameters(0.0, -2.0)
  def test_mock_client_rejects_non_positive_speed(self, bad_speed: float):
    with self.assertRaisesRegex(ValueError, "speed must be positive"):
      mock.MockClient(speed=bad_speed)


class RunTapeTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.rollout_dir = os.path.join(self.create_tempdir().full_path, "t1")

  @parameterized.parameters(0.0, -1.0)
  def test_rejects_non_positive_speed_without_touching_rollout_dir(
      self, bad_speed: float
  ):
    os.makedirs(self.rollout_dir, exist_ok=True)
    marker = os.path.join(self.rollout_dir, schemas.ERROR_FILENAME)
    dataset.write_json_atomic(marker, {"keep": True})

    with self.assertRaisesRegex(ValueError, "speed must be positive"):
      asyncio.run(
          inference.run_tape(
              _tape(), mock.MockClient(), self.rollout_dir, speed=bad_speed
          )
      )
    self.assertTrue(os.path.isfile(marker))

  def test_streams_distinct_chunks_frames_and_records_audio_and_events(self):
    script = [
        (0.2, base.ServerEvent(base.INPUT_TRANSCRIPT, text="hi there")),
        (0.2, base.ServerEvent(base.RESUMPTION_HANDLE, text="")),
        *mock.reply(at_s=1.0, seconds=0.6),
        (1.3, base.ServerEvent(base.INTERRUPTED)),
        (
            _DURATION_S + schemas.TAIL_S - 2.0,
            base.ServerEvent(base.OUTPUT_TRANSCRIPT, text="tail reply"),
        ),
        (
            _DURATION_S + schemas.TAIL_S + 2.0,
            base.ServerEvent(base.OUTPUT_TRANSCRIPT, text="past tail"),
        ),
    ]
    frames_before_chunk: list[int] = []

    class OrderTrackingClient(mock.MockClient):

      @contextlib.asynccontextmanager
      async def connect(self, resume_handle=None):
        async with super().connect(resume_handle) as session:
          orig_send_audio = session.send_audio

          async def record_and_send(pcm: bytes, sample_rate: int) -> None:
            frames_before_chunk.append(self.sessions[-1].frames)
            await orig_send_audio(pcm, sample_rate)

          session.send_audio = record_and_send
          yield session

    client = OrderTrackingClient([script], speed=_SPEED)
    media = _media(trailing_frame=True)

    result = _run(client, self.rollout_dir, media=media, speed=_SPEED)

    self.assertEqual(
        result, inference.TapeResult("t1", "completed", sessions=1)
    )
    (sent,) = client.sessions
    self.assertEqual(sent.audio_chunks, list(media.audio_chunks))
    self.assertEqual(sent.audio_bytes, 20 * 200)
    self.assertEqual(sent.frame_jpegs, [b"jpeg0", b"jpeg1", b"jpeg2"])
    self.assertEqual(sent.frames, 3)
    # Frames at t=0.0 and t=1.0 precede audio chunks at equal timestamps.
    self.assertEqual(frames_before_chunk[0], 1)
    self.assertEqual(frames_before_chunk[9], 1)
    self.assertEqual(frames_before_chunk[10], 2)
    self.assertTrue(sent.audio_ended)
    self.assertEmpty(validation.rollout_dir_errors(self.rollout_dir))
    start, end = _voiced_span_s(os.path.join(self.rollout_dir, "output.wav"))
    self.assertAlmostEqual(start, 1.0, delta=0.4)
    self.assertAlmostEqual(end - start, 0.3, delta=0.3)
    events = _read_events(self.rollout_dir)
    kinds = [e["type"] for e in events]
    self.assertIn("input_transcript", kinds)
    self.assertIn("output_transcript", kinds)
    self.assertIn("interrupted", kinds)
    self.assertIn("turn_complete", kinds)
    self.assertEqual(kinds.count("audio_end"), 1)
    audio_end_t = next(e["t_sec"] for e in events if e["type"] == "audio_end")
    self.assertAlmostEqual(audio_end_t, 1.9, delta=0.6)
    texts = [e.get("text") for e in events]
    self.assertIn("tail reply", texts)
    self.assertNotIn("past tail", texts)
    rollout = dataset.read_json(os.path.join(self.rollout_dir, "rollout.json"))
    self.assertEqual(rollout["format_version"], schemas.FORMAT_VERSION)
    self.assertEqual(rollout["tape_id"], "t1")
    self.assertEqual(rollout["status"], "completed")
    self.assertEqual(rollout["client"], {"client": "mock", "scripts": 1})
    self.assertTrue(rollout["video"])
    self.assertEqual(rollout["audio_sample_rate"], _RATE)
    self.assertEqual(rollout["audio_chunk_samples"], 100)
    self.assertEqual(rollout["n_frames"], 3)
    self.assertEqual(rollout["attempts"], 1)
    self.assertEqual(rollout["sessions"], 1)
    self.assertEqual(rollout["reconnect_gaps_s"], [])

  def test_cleans_stale_rollout_files_and_broken_symlinks(self):
    os.makedirs(self.rollout_dir, exist_ok=True)
    for stale in (schemas.ERROR_FILENAME, schemas.TRANSCRIPT_FILENAME):
      dataset.write_json_atomic(
          os.path.join(self.rollout_dir, stale), {"stale": True}
      )
    os.symlink(
        "/nonexistent/target.wav",
        os.path.join(self.rollout_dir, schemas.OUTPUT_AUDIO_FILENAME),
    )

    result = _run(mock.MockClient(speed=_FAST_SPEED), self.rollout_dir)

    self.assertEqual(result.status, "completed")
    self.assertFalse(
        os.path.lexists(os.path.join(self.rollout_dir, schemas.ERROR_FILENAME))
    )
    self.assertFalse(
        os.path.lexists(
            os.path.join(self.rollout_dir, schemas.TRANSCRIPT_FILENAME)
        )
    )
    self.assertTrue(
        os.path.isfile(
            os.path.join(self.rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
        )
    )

  def test_loads_audio_only_when_client_does_not_support_video(self):
    tape_dir = self.create_tempdir().full_path
    audio_io.write_pcm16(
        os.path.join(tape_dir, schemas.AUDIO_FILENAME),
        b"\x01\x00" * 1024,
        16000,
    )
    tape = _tape(tape_id="disk", tape_dir=tape_dir, duration_s=0.1)
    client = mock.MockClient(speed=_FAST_SPEED)
    client.supports_video = False

    result = asyncio.run(
        inference.run_tape(tape, client, self.rollout_dir, speed=_FAST_SPEED)
    )

    self.assertEqual(result.status, "completed")
    self.assertEqual(client.sessions[0].frames, 0)
    rollout = dataset.read_json(os.path.join(self.rollout_dir, "rollout.json"))
    self.assertFalse(rollout["video"])
    self.assertEqual(rollout["n_frames"], 0)

  def test_loads_video_frames_from_disk_when_supported(self):
    tape_dir = self.create_tempdir().full_path
    audio_io.write_pcm16(
        os.path.join(tape_dir, schemas.AUDIO_FILENAME),
        b"\x01\x00" * 1024,
        16000,
    )
    tape = _tape(tape_id="disk", tape_dir=tape_dir, duration_s=0.1)
    client = mock.MockClient(speed=_FAST_SPEED)
    fake_frames = [media_lib.Frame(0.0, b"frame0")]

    with mock_lib.patch.object(
        media_lib, "video_frames", return_value=fake_frames
    ) as mock_vf:
      result = asyncio.run(
          inference.run_tape(tape, client, self.rollout_dir, speed=_FAST_SPEED)
      )

    self.assertEqual(result.status, "completed")
    mock_vf.assert_called_once_with(tape.video_path, fps=media_lib.FRAME_FPS)
    self.assertEqual(client.sessions[0].frame_jpegs, [b"frame0"])

  def test_tape_clock_starts_when_first_session_opens(self):
    # A slow handshake must not shift the tape: the reply still lands at 1 s.
    class SlowClient(mock.MockClient):

      @contextlib.asynccontextmanager
      async def connect(self, resume_handle=None):
        await asyncio.sleep(2.0 / _SPEED)
        async with super().connect(resume_handle) as session:
          yield session

    client = SlowClient([list(mock.reply(at_s=1.0, seconds=0.5))], speed=_SPEED)

    _run(client, self.rollout_dir, speed=_SPEED)

    start, _ = _voiced_span_s(os.path.join(self.rollout_dir, "output.wav"))
    self.assertAlmostEqual(start, 1.0, delta=0.4)

  def test_rotates_on_go_away_keeping_last_non_empty_handle(self):
    fourth = list(mock.reply(at_s=0.1, seconds=0.3))

    class CoordinatedRotateClient(mock.MockClient):

      @contextlib.asynccontextmanager
      async def connect(self, resume_handle=None):
        if len(self.sessions) == 1:
          await asyncio.sleep(0.5 / _SPEED)
        async with super().connect(resume_handle) as session:
          idx = len(self.sessions)
          if idx == 1:

            async def rotate_mid_tape():
              yield base.ServerEvent(base.RESUMPTION_HANDLE, text="h1")
              while len(self.sessions[0].audio_chunks) < 5:
                await asyncio.sleep(0.002)
              yield base.ServerEvent(base.GO_AWAY)

            session.receive = rotate_mid_tape
          elif idx == 2:

            async def rotate_in_tail_after_empty_handle():
              yield base.ServerEvent(base.RESUMPTION_HANDLE, text="h2")
              yield base.ServerEvent(base.RESUMPTION_HANDLE, text="")
              while not self.sessions[1].audio_ended:
                await asyncio.sleep(0.002)
              yield base.ServerEvent(base.GO_AWAY)

            session.receive = rotate_in_tail_after_empty_handle
          elif idx == 3:

            async def rotate_again_in_tail():
              yield base.ServerEvent(base.RESUMPTION_HANDLE, text="h3")
              yield base.ServerEvent(base.GO_AWAY)

            session.receive = rotate_again_in_tail
          yield session

    client = CoordinatedRotateClient([[], [], [], fourth], speed=_SPEED)
    media = _media()

    result = _run(client, self.rollout_dir, media=media, speed=_SPEED)

    self.assertEqual(result.sessions, 4)  # Exactly MAX_ROTATIONS = 3 rotations.
    self.assertEqual(
        [s.resume_handle for s in client.sessions], [None, "h1", "h2", "h3"]
    )
    sent_chunks = list(
        itertools.chain.from_iterable(s.audio_chunks for s in client.sessions)
    )
    self.assertEqual(sent_chunks, list(media.audio_chunks))
    self.assertEmpty(client.sessions[2].audio_chunks)
    self.assertEqual(
        [s.audio_ended for s in client.sessions], [False, True, False, False]
    )
    events = _read_events(self.rollout_dir)
    kinds = [e["type"] for e in events]
    self.assertEqual(kinds.count("session_start"), 4)
    self.assertEqual(
        [e["resumed"] for e in events if e["type"] == "session_start"],
        [False, True, True, True],
    )
    self.assertEqual(kinds.count("go_away"), 3)
    self.assertEqual(kinds.count("audio_end"), 1)
    rollout = dataset.read_json(os.path.join(self.rollout_dir, "rollout.json"))
    self.assertEqual(rollout["attempts"], 1)
    self.assertEqual(rollout["sessions"], 4)
    self.assertLen(rollout["reconnect_gaps_s"], 3)
    self.assertGreaterEqual(rollout["reconnect_gaps_s"][0], 0.35)
    self.assertLess(rollout["reconnect_gaps_s"][0], 3.0)
    for gap in rollout["reconnect_gaps_s"]:
      self.assertGreaterEqual(gap, 0.0)

  @parameterized.named_parameters(
      (
          "audio_turn_with_prior_and_mid_turn_handles",
          [
              base.ServerEvent(base.RESUMPTION_HANDLE, text="h0"),
              base.ServerEvent(base.AUDIO, audio=mock.tone(0.2)),
              base.ServerEvent(base.GO_AWAY),
              base.ServerEvent("custom_marker"),
              base.ServerEvent(base.RESUMPTION_HANDLE, text="h1"),
              base.ServerEvent(base.AUDIO, audio=mock.tone(0.25)),
              base.ServerEvent(base.TURN_COMPLETE),
              base.ServerEvent(base.INPUT_TRANSCRIPT, text="after_break"),
          ],
          "h1",
      ),
      (
          "transcript_turn_with_handle_after_turn_complete",
          [
              base.ServerEvent(base.OUTPUT_TRANSCRIPT, text="thinking"),
              base.ServerEvent(base.GO_AWAY),
              base.ServerEvent(base.AUDIO, audio=mock.tone(0.45)),
              base.ServerEvent(base.TURN_COMPLETE),
              base.ServerEvent(base.RESUMPTION_HANDLE, text="h_post"),
              base.ServerEvent(base.INPUT_TRANSCRIPT, text="after_break"),
          ],
          "h_post",
      ),
      (
          "interrupted_ends_active_turn",
          [
              base.ServerEvent(base.RESUMPTION_HANDLE, text="h_int"),
              base.ServerEvent(base.AUDIO, audio=mock.tone(0.5)),
              base.ServerEvent(base.GO_AWAY),
              base.ServerEvent(base.INTERRUPTED),
              base.ServerEvent(base.INPUT_TRANSCRIPT, text="after_break"),
          ],
          "h_int",
      ),
  )
  def test_go_away_waits_for_active_turn_and_handle_before_rotating(
      self,
      first_events: list[base.ServerEvent],
      expected_handle: str,
  ):
    class ActiveTurnClient(mock.MockClient):

      @contextlib.asynccontextmanager
      async def connect(self, resume_handle=None):
        async with super().connect(resume_handle) as session:
          if len(self.sessions) == 1:

            async def stream_first():
              for ev in first_events:
                await asyncio.sleep(0)
                yield ev

            session.receive = stream_first
          yield session

    # Use speed=10 so GO_AWAY_GRACE_S / speed = 200 ms is generous while the
    # short 0.1 s tape + 8 s tail finishes in ~0.8 s.
    client = ActiveTurnClient([[], []], speed=_SPEED)
    tape = _tape(duration_s=0.1)
    short_media = media_lib.Media(
        audio_chunks=[b"\x01\x00" * 100],
        sample_rate=_RATE,
        chunk_samples=100,
        frames=(),
    )

    result = _run(
        client,
        self.rollout_dir,
        tape=tape,
        media=short_media,
        video=False,
        speed=_SPEED,
    )

    self.assertEqual(result.status, "completed")
    self.assertEqual(result.sessions, 2)
    self.assertEqual(
        [s.resume_handle for s in client.sessions], [None, expected_handle]
    )
    events = _read_events(self.rollout_dir)
    self.assertNotIn("after_break", [e.get("text") for e in events])
    if expected_handle != "h_int":
      start, end = _voiced_span_s(os.path.join(self.rollout_dir, "output.wav"))
      self.assertGreaterEqual(end - start, 0.4)

  @parameterized.named_parameters(
      ("grace_timeout_with_duplicate_go_away", "hang"),
      ("eof_during_grace", "eof"),
      ("connection_error_during_grace", "error"),
  )
  def test_go_away_rotates_after_grace_or_stream_close_during_active_turn(
      self, ending: str
  ):
    class GraceEndingClient(mock.MockClient):

      @contextlib.asynccontextmanager
      async def connect(self, resume_handle=None):
        async with super().connect(resume_handle) as session:
          if len(self.sessions) == 1:

            async def incomplete_turn():
              yield base.ServerEvent(base.RESUMPTION_HANDLE, text="h_grace")
              yield base.ServerEvent(base.AUDIO, audio=mock.tone(0.2))
              yield base.ServerEvent(base.GO_AWAY)
              if ending == "hang":
                yield base.ServerEvent(base.GO_AWAY)
                await asyncio.Event().wait()
              elif ending == "error":
                raise ConnectionError("closed during grace")

            session.receive = incomplete_turn
          yield session

    self.assertEqual(inference.GO_AWAY_GRACE_S, 2.0)
    client = GraceEndingClient([[], []], speed=_SPEED)
    short_media = media_lib.Media(
        audio_chunks=[b"\x01\x00" * 100],
        sample_rate=_RATE,
        chunk_samples=100,
        frames=(),
    )

    result = _run(
        client,
        self.rollout_dir,
        tape=_tape(duration_s=0.1),
        media=short_media,
        video=False,
        speed=_SPEED,
    )

    self.assertEqual(result.status, "completed")
    self.assertEqual(result.sessions, 2)
    self.assertEqual(
        [s.resume_handle for s in client.sessions], [None, "h_grace"]
    )
    if ending == "hang":
      events = _read_events(self.rollout_dir)
      go_away_t = next(e["t_sec"] for e in events if e["type"] == "go_away")
      resumed_t = next(
          e["t_sec"]
          for e in events
          if e["type"] == "session_start" and e["resumed"]
      )
      self.assertGreaterEqual(resumed_t - go_away_t, 1.8)
      self.assertLess(resumed_t - go_away_t, 5.0)

  def test_go_away_without_handle_restarts_tape_and_fails_after_max_attempts(
      self,
  ):
    client = mock.MockClient(
        [[(0.0, base.ServerEvent(base.GO_AWAY))]], speed=_FAST_SPEED
    )

    result = _run(client, self.rollout_dir)

    self.assertEqual(result.status, "failed")
    self.assertLen(client.sessions, 5)
    self.assertEqual(result.sessions, 1)
    self.assertIn("without a resumption handle", result.error)

  def test_exceeding_max_go_away_rotations_fails_after_retries(self):
    # Four GO_AWAY rotations in one attempt exceed MAX_ROTATIONS = 3.
    rotating_script = [
        (0.0, base.ServerEvent(base.RESUMPTION_HANDLE, text="h")),
        (0.02, base.ServerEvent(base.GO_AWAY)),
    ]
    client = mock.MockClient([rotating_script] * 5, speed=_FAST_SPEED)

    result = _run(client, self.rollout_dir)

    self.assertEqual(result.status, "failed")
    self.assertEqual(result.sessions, 4)
    self.assertLen(client.sessions, 5 * 4)
    self.assertIn("rotated too many times", result.error)

  def test_restarts_whole_tape_from_scratch_on_unplanned_drops(self):
    class FlakyClient(mock.MockClient):

      def __init__(self):
        super().__init__(
            [list(mock.reply(at_s=0.5, seconds=0.3))], speed=_FAST_SPEED
        )
        self.attempts = 0

      @contextlib.asynccontextmanager
      async def connect(self, resume_handle=None):
        self.attempts += 1
        attempt = self.attempts
        if attempt == 1:
          raise ConnectionError("handshake timeout")
        async with super().connect(resume_handle) as session:
          if attempt == 2:

            async def early_eof():
              if False:  # pylint: disable=using-constant-test
                yield base.ServerEvent(base.TURN_COMPLETE)

            session.receive = early_eof
          elif attempt == 3:
            orig_send = session.send_audio

            async def fail_after_partial_audio(
                pcm: bytes, sample_rate: int
            ) -> None:
              await orig_send(pcm, sample_rate)
              if len(self.sessions[-1].audio_chunks) == 3:
                raise OSError("broken pipe")

            async def handle_and_partial_speech():
              yield base.ServerEvent(base.RESUMPTION_HANDLE, text="stale_h")
              yield base.ServerEvent(base.AUDIO, audio=mock.tone(1.5))
              await asyncio.Event().wait()

            session.send_audio = fail_after_partial_audio
            session.receive = handle_and_partial_speech
          yield session

    flaky = FlakyClient()
    media = _media()

    result = _run(flaky, self.rollout_dir, media=media)

    self.assertEqual(result.status, "completed")
    self.assertEqual(result.sessions, 1)
    self.assertEqual(flaky.attempts, 4)
    # Winning attempt opened fresh (resume_handle=None) and re-sent all chunks.
    self.assertEqual(
        [s.resume_handle for s in flaky.sessions], [None, None, None]
    )
    self.assertEqual(flaky.sessions[-1].audio_chunks, list(media.audio_chunks))
    # Failed attempt 3's 1.5 s audio was discarded; only attempt 4's 0.3 s kept.
    start, end = _voiced_span_s(os.path.join(self.rollout_dir, "output.wav"))
    self.assertLess(end - start, 0.6)
    rollout = dataset.read_json(os.path.join(self.rollout_dir, "rollout.json"))
    self.assertEqual(rollout["attempts"], 4)
    self.assertEqual(rollout["sessions"], 1)
    self.assertEqual(rollout["reconnect_gaps_s"], [])

  def test_exhausted_connection_retries_backoff_and_write_error(self):
    class BrokenClient(mock.MockClient):

      def __init__(self):
        super().__init__(speed=_FAST_SPEED)
        self.attempts = 0

      @contextlib.asynccontextmanager
      async def connect(self, resume_handle=None):
        del resume_handle
        self.attempts += 1
        raise ConnectionError("refused")
        yield  # pylint: disable=unreachable

    broken = BrokenClient()
    real_sleep = asyncio.sleep
    sleeps: list[float] = []

    async def record_sleep(delay: float) -> None:
      sleeps.append(round(delay, 6))
      await real_sleep(delay)

    with mock_lib.patch.object(asyncio, "sleep", side_effect=record_sleep):
      failed = _run(broken, self.rollout_dir)

    self.assertEqual(failed.status, "failed")
    self.assertEqual(failed.sessions, 0)
    self.assertEqual(broken.attempts, 5)
    self.assertEqual(sleeps, [0.005, 0.01, 0.02, 0.04])
    self.assertEqual(failed.error, "ConnectionError: refused")
    self.assertFalse(
        os.path.exists(
            os.path.join(self.rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
        )
    )
    events = _read_events(self.rollout_dir)
    self.assertEqual(events[-1]["type"], "connection_error")
    self.assertEqual(events[-1]["error"], "refused")
    error = dataset.read_json(os.path.join(self.rollout_dir, "error.json"))
    self.assertEqual(error["error"], "ConnectionError: refused")
    self.assertEmpty(validation.rollout_dir_errors(self.rollout_dir))

  def test_watchdog_timeout_retries_hung_session_and_fails_cleanly(self):
    self.assertEqual(inference.WATCHDOG_GRACE_S, 30.0)

    class HungHandshakeClient(mock.MockClient):

      def __init__(self):
        super().__init__(speed=_FAST_SPEED)
        self.attempts = 0

      @contextlib.asynccontextmanager
      async def connect(self, resume_handle=None):
        del resume_handle
        self.attempts += 1
        await asyncio.Event().wait()
        yield  # pylint: disable=unreachable

    hung = HungHandshakeClient()
    with (
        mock_lib.patch.object(inference, "WATCHDOG_GRACE_S", 0.02),
        mock_lib.patch.object(inference, "MAX_ATTEMPTS", 2),
    ):
      result = _run(
          hung, self.rollout_dir, tape=_tape(duration_s=0.1), video=False
      )

    self.assertEqual(result.status, "failed")
    self.assertEqual(hung.attempts, 2)
    self.assertIn("TimeoutError", result.error)
    self.assertEmpty(validation.rollout_dir_errors(self.rollout_dir))

  def test_send_exception_takes_precedence_over_simultaneous_receive_eof(self):
    class SimultaneousFailClient(mock.MockClient):

      @contextlib.asynccontextmanager
      async def connect(self, resume_handle=None):
        async with super().connect(resume_handle) as session:

          async def fail_immediately(jpeg: bytes) -> None:
            del jpeg
            raise RuntimeError("send bug")

          async def empty_receive():
            if False:  # pylint: disable=using-constant-test
              yield base.ServerEvent(base.TURN_COMPLETE)

          session.send_frame = fail_immediately
          session.receive = empty_receive
          yield session

    result = _run(SimultaneousFailClient(), self.rollout_dir, video=True)

    self.assertEqual(result.status, "failed")
    self.assertEqual(result.sessions, 1)
    self.assertEqual(result.error, "RuntimeError: send bug")

  def test_paces_audio_chunks_causally_at_chunk_end(self):
    sleep_targets: list[float] = []
    sent_order: list[str] = []

    class RecordingClient(mock.MockClient):

      @contextlib.asynccontextmanager
      async def connect(self, resume_handle=None):
        async with super().connect(resume_handle) as session:

          async def rec_audio(pcm: bytes, sample_rate: int) -> None:
            del pcm, sample_rate
            sent_order.append("audio")

          async def rec_frame(jpeg: bytes) -> None:
            del jpeg
            sent_order.append("frame")

          session.send_audio = rec_audio
          session.send_frame = rec_frame
          yield session

    async def fake_sleep_until(self_streamer, t_s: float) -> None:
      del self_streamer
      sleep_targets.append(round(t_s, 6))

    small_media = media_lib.Media(
        audio_chunks=[b"\x01\x00" * 100, b"\x02\x00" * 100, b"\x03\x00" * 100],
        sample_rate=1000,
        chunk_samples=100,  # 0.1 s per chunk -> ready at 0.1, 0.2, 0.3 s
        frames=[
            media_lib.Frame(0.0, b"f0"),
            media_lib.Frame(0.2, b"f2"),
        ],
    )
    with mock_lib.patch.object(
        inference._Streamer, "_sleep_until", new=fake_sleep_until
    ):
      result = asyncio.run(
          inference.run_tape(
              _tape(duration_s=0.3),
              RecordingClient(),
              self.rollout_dir,
              media=small_media,
              speed=_FAST_SPEED,
          )
      )

    self.assertEqual(result.status, "completed")
    # Order: frame(0.0), audio0(0.1), audio1(0.2), frame(0.2), audio2(0.3).
    self.assertEqual(sent_order, ["frame", "audio", "audio", "frame", "audio"])
    self.assertEqual(
        sleep_targets[:5],
        [0.0, 0.1, 0.2, 0.2, 0.3],
    )

  def test_media_load_failure_writes_only_error_json(self):
    missing_dir = os.path.join(self.create_tempdir().full_path, "missing")

    bad_media = asyncio.run(
        inference.run_tape(
            _tape(tape_dir="/nonexistent"),
            mock.MockClient(speed=_FAST_SPEED),
            missing_dir,
            video=False,
            speed=_FAST_SPEED,
        )
    )

    self.assertEqual(bad_media.status, "failed")
    self.assertEqual(os.listdir(missing_dir), [schemas.ERROR_FILENAME])
    self.assertEmpty(validation.rollout_dir_errors(missing_dir))

  @parameterized.parameters("eof", "connection_error", "go_away")
  def test_close_or_error_at_tail_deadline_completes_via_run_tape(
      self, ending: str
  ):
    short_duration_s = 0.1

    class CloseAtDeadlineClient(mock.MockClient):

      @contextlib.asynccontextmanager
      async def connect(self, resume_handle=None):
        async with super().connect(resume_handle) as session:

          async def close_at_tail_end():
            if ending == "go_away":
              yield base.ServerEvent(base.RESUMPTION_HANDLE, text="h1")
            while not self.sessions[-1].audio_ended:
              await asyncio.sleep(0.001)
            await asyncio.sleep(0)
            # Advance the monotonic clock past duration_s + TAIL_S while _send
            # is parked on _sleep_until so receive finishes first at deadline.
            time.sleep((short_duration_s + schemas.TAIL_S + 0.2) / _FAST_SPEED)
            if ending == "connection_error":
              raise ConnectionError("server closed at deadline")
            if ending == "go_away":
              yield base.ServerEvent(base.GO_AWAY)

          session.receive = close_at_tail_end
          yield session

    short_media = media_lib.Media(
        audio_chunks=[b"\x01\x00" * 100],
        sample_rate=_RATE,
        chunk_samples=100,
        frames=(),
    )

    result = _run(
        CloseAtDeadlineClient(speed=_FAST_SPEED),
        self.rollout_dir,
        tape=_tape(duration_s=short_duration_s),
        media=short_media,
        video=False,
    )

    self.assertEqual(result.status, "completed")
    self.assertEqual(result.sessions, 1)
    rollout = dataset.read_json(os.path.join(self.rollout_dir, "rollout.json"))
    self.assertEqual(rollout["attempts"], 1)

  @parameterized.parameters(
      ("end_audio", "eof"),
      ("trailing_frame", "eof"),
      ("end_audio", "go_away"),
  )
  def test_close_after_deadline_with_unsent_media_fails(
      self, stall_mode: str, ending: str
  ):
    class StalledMediaClient(mock.MockClient):

      @contextlib.asynccontextmanager
      async def connect(self, resume_handle=None):
        async with super().connect(resume_handle) as session:
          orig_frame = session.send_frame

          async def stall_end() -> None:
            await asyncio.Event().wait()

          async def stall_trailing_frame(jpeg: bytes) -> None:
            if jpeg == b"jpeg2":
              await asyncio.Event().wait()
            await orig_frame(jpeg)

          async def close_at_deadline():
            if ending == "go_away":
              yield base.ServerEvent(base.RESUMPTION_HANDLE, text="h1")
            await asyncio.sleep(
                (_DURATION_S + schemas.TAIL_S + 0.1) / _FAST_SPEED
            )
            if ending == "go_away":
              yield base.ServerEvent(base.GO_AWAY)

          if stall_mode == "end_audio":
            session.end_audio = stall_end
          else:
            session.send_frame = stall_trailing_frame
          session.receive = close_at_deadline
          yield session

    client = StalledMediaClient(speed=_FAST_SPEED)
    with mock_lib.patch.object(inference, "MAX_ATTEMPTS", 1):
      result = _run(
          client,
          self.rollout_dir,
          media=_media(trailing_frame=True),
      )

    self.assertEqual(result.status, "failed")
    self.assertIn("before user media finished", result.error)
    self.assertEqual(
        client.sessions[0].audio_ended, stall_mode == "trailing_frame"
    )
    self.assertFalse(
        os.path.exists(
            os.path.join(self.rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
        )
    )

  @parameterized.parameters("describe", "rollout_json")
  def test_post_stream_write_or_describe_error_records_failed_rollout(
      self, failure_stage: str
  ):
    class BadDescribeClient(mock.MockClient):

      def describe(self):
        raise RuntimeError("describe boom")

    if failure_stage == "describe":
      result = _run(BadDescribeClient(speed=_FAST_SPEED), self.rollout_dir)
      expected_err = "RuntimeError: describe boom"
    else:
      orig_write = dataset.write_json_atomic

      def fail_on_rollout_json(path: str, payload):
        if path.endswith(schemas.ROLLOUT_FILENAME):
          raise OSError("disk full")
        orig_write(path, payload)

      with mock_lib.patch.object(
          dataset, "write_json_atomic", side_effect=fail_on_rollout_json
      ):
        result = _run(mock.MockClient(speed=_FAST_SPEED), self.rollout_dir)
      expected_err = "OSError: disk full"

    self.assertEqual(result.status, "failed")
    self.assertEqual(result.error, expected_err)
    self.assertFalse(
        os.path.exists(
            os.path.join(self.rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
        )
    )
    self.assertEmpty(validation.rollout_dir_errors(self.rollout_dir))

  def test_external_cancellation_cleans_up_child_tasks(self):
    opened = asyncio.Event()

    class SignalingClient(mock.MockClient):

      @contextlib.asynccontextmanager
      async def connect(self, resume_handle=None):
        async with super().connect(resume_handle) as session:
          opened.set()
          yield session

    async def cancel_mid_stream():
      task = asyncio.create_task(
          inference.run_tape(
              _tape(),
              SignalingClient(speed=_SPEED),
              self.rollout_dir,
              media=_media(),
              speed=_SPEED,
          )
      )
      await opened.wait()
      await asyncio.sleep(0)
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task
      current = asyncio.current_task()
      leaked = [t for t in asyncio.all_tasks() if t is not current]
      self.assertEmpty(leaked)

    asyncio.run(cancel_mid_stream())


class RunInferenceTest(parameterized.TestCase):

  def _make_disk_tape(self, root: str, tape_id: str) -> schemas.Tape:
    tape_dir = os.path.join(root, tape_id)
    os.makedirs(tape_dir, exist_ok=True)
    audio_io.write_pcm16(
        os.path.join(tape_dir, schemas.AUDIO_FILENAME),
        b"\x01\x00" * 320,
        16000,
    )
    return _tape(tape_id=tape_id, tape_dir=tape_dir, duration_s=0.02)

  def test_rejects_invalid_arguments(self):
    tempdir = self.create_tempdir().full_path
    with self.assertRaisesRegex(ValueError, "num_workers must be at least 1"):
      asyncio.run(
          inference.run_inference([], tempdir, mock.MockClient, num_workers=0)
      )
    with self.assertRaisesRegex(ValueError, "speed must be positive"):
      asyncio.run(
          inference.run_inference([], tempdir, mock.MockClient, speed=0.0)
      )
    dup = _tape(tape_id="dup")
    with self.assertRaisesRegex(ValueError, "unique tape ids"):
      asyncio.run(inference.run_inference([dup, dup], tempdir, mock.MockClient))

  def test_default_skip_existing_false_reruns_completed_rollout(self):
    tapes_root = self.create_tempdir().full_path
    rollouts_dir = self.create_tempdir().full_path
    tape = self._make_disk_tape(tapes_root, "t1")
    created_clients: list[mock.MockClient] = []

    def factory():
      created_clients.append(mock.MockClient(speed=_FAST_SPEED))
      return created_clients[-1]

    asyncio.run(
        inference.run_inference(
            [tape], rollouts_dir, factory, video=False, speed=_FAST_SPEED
        )
    )
    asyncio.run(
        inference.run_inference(
            [tape], rollouts_dir, factory, video=False, speed=_FAST_SPEED
        )
    )

    self.assertLen(created_clients, 2)
    self.assertLen(created_clients[1].sessions, 1)

  def test_skip_existing_keeps_matching_completed_and_writes_results_json(self):
    tapes_root = self.create_tempdir().full_path
    rollouts_dir = self.create_tempdir().full_path
    tapes = [
        self._make_disk_tape(tapes_root, tid)
        for tid in (
            "t_done",
            "t_bool_sessions",
            "t_wrong_client",
            "t_wrong_video",
            "t_wrong_id",
            "t_bad_status",
            "t_wav_only",
            "t_missing_wav",
            "t_failed",
            "t_corrupt",
            "t_fresh",
        )
    ]

    class TwoSessionSameDescribeClient(mock.MockClient):

      def describe(self):
        return {"client": "mock", "scripts": 1}

    # 1. Matching completed rollout (with sessions=2 preserved on skip).
    asyncio.run(
        inference.run_tape(
            tapes[0],
            TwoSessionSameDescribeClient(
                [
                    [
                        (
                            0.0,
                            base.ServerEvent(base.RESUMPTION_HANDLE, text="h"),
                        ),
                        (0.01, base.ServerEvent(base.GO_AWAY)),
                    ],
                    [],
                ],
                speed=_FAST_SPEED,
            ),
            os.path.join(rollouts_dir, "t_done"),
            video=False,
            speed=_FAST_SPEED,
        )
    )
    # 2. Matching completed rollout with boolean `sessions` falls back to 0.
    asyncio.run(
        inference.run_tape(
            tapes[1],
            mock.MockClient(speed=_FAST_SPEED),
            os.path.join(rollouts_dir, "t_bool_sessions"),
            video=False,
            speed=_FAST_SPEED,
        )
    )
    bool_rollout_path = os.path.join(
        rollouts_dir, "t_bool_sessions", schemas.ROLLOUT_FILENAME
    )
    bool_rollout = dataset.read_json(bool_rollout_path)
    bool_rollout["sessions"] = True
    dataset.write_json_atomic(bool_rollout_path, bool_rollout)

    # 3. Completed rollout from a different client config must re-run.
    asyncio.run(
        inference.run_tape(
            tapes[2],
            mock.MockClient([[], []], speed=_FAST_SPEED),
            os.path.join(rollouts_dir, "t_wrong_client"),
            video=False,
            speed=_FAST_SPEED,
        )
    )

    # 4. Completed rollout with mismatched `video` setting must re-run.
    with mock_lib.patch.object(media_lib, "video_frames", return_value=[]):
      asyncio.run(
          inference.run_tape(
              tapes[3],
              mock.MockClient(speed=_FAST_SPEED),
              os.path.join(rollouts_dir, "t_wrong_video"),
              video=True,
              speed=_FAST_SPEED,
          )
      )

    # 5. Valid files whose rollout.json tape_id mismatches must re-run.
    os.makedirs(os.path.join(rollouts_dir, "t_wrong_id"))
    audio_io.write_pcm16(
        os.path.join(rollouts_dir, "t_wrong_id", schemas.OUTPUT_AUDIO_FILENAME),
        b"\x00\x00" * 100,
        24000,
    )
    dataset.write_json_atomic(
        os.path.join(rollouts_dir, "t_wrong_id", schemas.ROLLOUT_FILENAME),
        {
            "format_version": schemas.FORMAT_VERSION,
            "tape_id": "other",
            "status": "completed",
            "client": {"client": "mock", "scripts": 1},
            "video": False,
        },
    )

    # 6. Valid files whose rollout.json status != "completed" must re-run.
    os.makedirs(os.path.join(rollouts_dir, "t_bad_status"))
    audio_io.write_pcm16(
        os.path.join(
            rollouts_dir, "t_bad_status", schemas.OUTPUT_AUDIO_FILENAME
        ),
        b"\x00\x00" * 100,
        24000,
    )
    dataset.write_json_atomic(
        os.path.join(rollouts_dir, "t_bad_status", schemas.ROLLOUT_FILENAME),
        {
            "format_version": schemas.FORMAT_VERSION,
            "tape_id": "t_bad_status",
            "status": "running",
            "client": {"client": "mock", "scripts": 1},
            "video": False,
        },
    )

    # 7. Folder with only output.wav (no rollout.json) must re-run.
    os.makedirs(os.path.join(rollouts_dir, "t_wav_only"))
    audio_io.write_pcm16(
        os.path.join(rollouts_dir, "t_wav_only", schemas.OUTPUT_AUDIO_FILENAME),
        b"\x00\x00" * 100,
        24000,
    )

    # 8. Incomplete rollout (rollout.json without output.wav) must re-run.
    os.makedirs(os.path.join(rollouts_dir, "t_missing_wav"))
    dataset.write_json_atomic(
        os.path.join(rollouts_dir, "t_missing_wav", schemas.ROLLOUT_FILENAME),
        {
            "format_version": schemas.FORMAT_VERSION,
            "tape_id": "t_missing_wav",
            "status": "completed",
            "client": {"client": "mock", "scripts": 1},
            "video": False,
        },
    )

    # 9. Rollout also carrying error.json must re-run even if files validate.
    os.makedirs(os.path.join(rollouts_dir, "t_failed"))
    audio_io.write_pcm16(
        os.path.join(rollouts_dir, "t_failed", schemas.OUTPUT_AUDIO_FILENAME),
        b"\x00\x00" * 100,
        24000,
    )
    dataset.write_json_atomic(
        os.path.join(rollouts_dir, "t_failed", schemas.ROLLOUT_FILENAME),
        {
            "format_version": schemas.FORMAT_VERSION,
            "tape_id": "t_failed",
            "status": "completed",
            "client": {"client": "mock", "scripts": 1},
            "video": False,
        },
    )
    dataset.write_json_atomic(
        os.path.join(rollouts_dir, "t_failed", schemas.ERROR_FILENAME),
        {"format_version": schemas.FORMAT_VERSION, "error": "boom"},
    )

    # 10. Corrupt JSON in rollout.json must re-run without crashing gather.
    os.makedirs(os.path.join(rollouts_dir, "t_corrupt"))
    audio_io.write_pcm16(
        os.path.join(rollouts_dir, "t_corrupt", schemas.OUTPUT_AUDIO_FILENAME),
        b"\x00\x00" * 100,
        24000,
    )
    with open(
        os.path.join(rollouts_dir, "t_corrupt", schemas.ROLLOUT_FILENAME),
        "wt",
        encoding="utf-8",
    ) as f:
      f.write("{corrupt")

    created_clients: list[mock.MockClient] = []
    done_callbacks: list[inference.TapeResult] = []

    def factory():
      created_clients.append(mock.MockClient(speed=_FAST_SPEED))
      return created_clients[-1]

    results = asyncio.run(
        inference.run_inference(
            tapes,
            rollouts_dir,
            factory,
            num_workers=2,
            skip_existing=True,
            video=False,
            speed=_FAST_SPEED,
            on_done=done_callbacks.append,
        )
    )

    self.assertEqual(
        results,
        [
            inference.TapeResult("t_done", "completed", sessions=2),
            inference.TapeResult("t_bool_sessions", "completed", sessions=0),
            inference.TapeResult("t_wrong_client", "completed", sessions=1),
            inference.TapeResult("t_wrong_video", "completed", sessions=1),
            inference.TapeResult("t_wrong_id", "completed", sessions=1),
            inference.TapeResult("t_bad_status", "completed", sessions=1),
            inference.TapeResult("t_wav_only", "completed", sessions=1),
            inference.TapeResult("t_missing_wav", "completed", sessions=1),
            inference.TapeResult("t_failed", "completed", sessions=1),
            inference.TapeResult("t_corrupt", "completed", sessions=1),
            inference.TapeResult("t_fresh", "completed", sessions=1),
        ],
    )
    # 9 tapes ran (t_done and t_bool_sessions skipped); spare_client was reused.
    self.assertLen(created_clients, 9)
    self.assertCountEqual(done_callbacks, results)
    self.assertEmpty(validation.validate_rollouts_dir(rollouts_dir))
    self.assertFalse(
        os.path.exists(os.path.join(rollouts_dir, schemas.MANIFEST_FILENAME))
    )
    summary = dataset.read_json(
        os.path.join(rollouts_dir, schemas.RESULTS_FILENAME)
    )
    self.assertEqual(
        [item["tape_id"] for item in summary["tapes"]],
        [t.tape_id for t in tapes],
    )
    self.assertEqual(summary["tapes"][0]["sessions"], 2)

    # Audio-only client with video=True still matches a `video: False` rollout,
    # and on_done=None works when all tapes are skipped.
    def audio_only_factory():
      client = mock.MockClient(speed=_FAST_SPEED)
      client.supports_video = False
      return client

    again = asyncio.run(
        inference.run_inference(
            [tapes[0]],
            rollouts_dir,
            audio_only_factory,
            skip_existing=True,
            video=True,
        )
    )
    self.assertEqual(
        again, [inference.TapeResult("t_done", "completed", sessions=2)]
    )

  def test_usage_event_logged_without_overwriting_t_sec_or_type(self):
    rollout_dir = os.path.join(self.create_tempdir().full_path, "u1")
    script = [
        (
            0.2,
            base.ServerEvent(
                base.USAGE,
                data={
                    "type": "spoofed",
                    "t_sec": 999.0,
                    "provider": "mock",
                    "cumulative": False,
                    "input_tokens": 42,
                    "output_tokens": 8,
                    "ignored_none": None,
                },
            ),
        ),
        (0.2, base.ServerEvent(base.USAGE, data={})),
    ]
    client = mock.MockClient([script], speed=_FAST_SPEED)
    result = _run(client, rollout_dir)
    self.assertEqual(
        result, inference.TapeResult("t1", "completed", sessions=1)
    )
    usage_events = [
        e for e in _read_events(rollout_dir) if e["type"] == "usage"
    ]
    self.assertLen(usage_events, 1)
    self.assertEqual(usage_events[0]["provider"], "mock")
    self.assertEqual(usage_events[0]["input_tokens"], 42)
    self.assertEqual(usage_events[0]["output_tokens"], 8)
    self.assertNotIn("ignored_none", usage_events[0])
    self.assertLess(usage_events[0]["t_sec"], 10.0)

  def test_usage_event_allows_event_type_and_t_s_keys(self):
    rollout_dir = os.path.join(self.create_tempdir().full_path, "u2")
    script = [(
        0.2,
        base.ServerEvent(
            base.USAGE,
            data={"event_type": "custom", "t_s": 5, "input_tokens": 7},
        ),
    )]
    client = mock.MockClient([script], speed=_FAST_SPEED)
    result = _run(client, rollout_dir)
    self.assertEqual(result.status, "completed")
    usage_events = [
        e for e in _read_events(rollout_dir) if e["type"] == "usage"
    ]
    self.assertLen(usage_events, 1)
    self.assertEqual(usage_events[0]["event_type"], "custom")
    self.assertEqual(usage_events[0]["t_s"], 5)

  def test_failed_tape_redacts_secrets_in_error_json_and_result(self):
    rollout_dir = os.path.join(self.create_tempdir().full_path, "f1")

    class _LeakyClient(base.LiveClient):
      name = "leaky"
      output_sample_rate = 16000

      @contextlib.asynccontextmanager
      async def connect(self, resume_handle=None):
        del resume_handle
        raise RuntimeError(
            "failed ws://user:pw@host/v1?token=tok123 with sk-secret-key"
        )
        yield  # pragma: no cover

    with mock_lib.patch.dict(
        os.environ, {"OPENAI_API_KEY": "sk-secret-key"}, clear=True
    ):
      result = _run(_LeakyClient(), rollout_dir)
    self.assertEqual(result.status, "failed")
    self.assertNotIn("sk-secret-key", result.error)
    self.assertNotIn("tok123", result.error)
    self.assertNotIn("pw", result.error)
    err_json = dataset.read_json(
        os.path.join(rollout_dir, schemas.ERROR_FILENAME)
    )
    raw = json.dumps(err_json)
    self.assertNotIn("sk-secret-key", raw)
    self.assertNotIn("tok123", raw)
    self.assertNotIn("pw", raw)

  def test_stream_tail_silence_pads_exact_multiple_and_logs_audio_end(self):
    sent_audio: list[bytes] = []
    ended: list[int] = []

    class _TailSession(base.LiveSession):

      async def send_audio(self, pcm: bytes, sample_rate: int) -> None:
        del sample_rate
        sent_audio.append(pcm)

      async def send_frame(self, jpeg: bytes) -> None:
        del jpeg

      async def end_audio(self) -> None:
        ended.append(len(sent_audio))

      async def receive(self):
        await asyncio.Event().wait()
        yield base.ServerEvent(base.TURN_COMPLETE)  # pragma: no cover

    class _TailClient(base.LiveClient):
      name = "tail"
      output_sample_rate = 16000
      stream_tail_silence = True

      @contextlib.asynccontextmanager
      async def connect(self, resume_handle=None):
        del resume_handle
        yield _TailSession()

    # 3999 * 0.064 + 2 * 0.064 = 256.064 s (exact multiple; floats overshoot).
    # Use small step count (2 user + 3 tail = 5) for fast execution, plus check
    # 0.14 s / 0.02 s = 7 exact chunks (0.14 / 0.02 == 7.000000000000001).
    small_chunk = b"\x02\x00" * 320  # 20 ms @ 16 kHz.
    media = media_lib.Media(
        audio_chunks=(small_chunk, small_chunk),
        sample_rate=16000,
        chunk_samples=320,
        frames=(),
    )
    tape = schemas.Tape(
        tape_id="t_tail",
        tape_dir="",
        duration_s=0.04,
        expectations=(),
    )
    out_dir = self.create_tempdir().full_path
    with mock_lib.patch.object(schemas, "TAIL_S", 0.10):
      result = asyncio.run(
          inference.run_tape(
              tape, _TailClient(), out_dir, media=media, video=False, speed=200
          )
      )
    self.assertEqual(result.status, "completed")
    self.assertEqual(ended, [2])
    self.assertLen(sent_audio, 7)
    self.assertEqual(sent_audio[:2], [small_chunk, small_chunk])
    self.assertEqual(sent_audio[2:], [b"\x00" * len(small_chunk)] * 5)


if __name__ == "__main__":
  absltest.main()
