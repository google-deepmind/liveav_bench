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

"""Tests for placing streamed model audio on the tape clock."""

import json
import os

from absl.testing import absltest

from liveav_bench import audio_io
from liveav_bench import recorder as recorder_lib
from liveav_bench import schemas
from liveav_bench import validation

# 10 samples per second keeps the arithmetic readable: 1 sample = 0.1 s.
_RATE = 10


class FakeClock:

  def __init__(self):
    self.t = 100.0  # Any start; the recorder only uses differences.

  def __call__(self) -> float:
    return self.t


def _tone(n: int, value: int = 1) -> bytes:
  return value.to_bytes(2, "little", signed=True) * n


def _samples(pcm: bytes) -> list[int]:
  return [
      int.from_bytes(pcm[i : i + 2], "little", signed=True)
      for i in range(0, len(pcm), 2)
  ]


class RecorderTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.clock = FakeClock()
    self.recorder = recorder_lib.Recorder(_RATE, clock=self.clock)
    self.recorder.start()

  def _at(self, t: float) -> None:
    self.clock.t = 100.0 + t

  def test_chunk_plays_when_it_arrives(self):
    self._at(0.5)
    self.recorder.add_audio(_tone(3))

    out = _samples(self.recorder.render(duration_s=1.0))

    self.assertEqual(out[:10], [0, 0, 0, 0, 0, 1, 1, 1, 0, 0])

  def test_a_burst_plays_back_to_back_not_on_top(self):
    # Two chunks arrive together; the second starts where the first ends.
    self._at(0.2)
    self.recorder.add_audio(_tone(3, value=1))
    self.recorder.add_audio(_tone(2, value=2))

    out = _samples(self.recorder.render(duration_s=1.0))

    self.assertEqual(out[:8], [0, 0, 1, 1, 1, 2, 2, 0])

  def test_interruption_drops_audio_not_yet_heard(self):
    self._at(0.0)
    self.recorder.add_audio(_tone(2, value=1))  # Heard in full: 0.0-0.2 s.
    self.recorder.add_audio(_tone(3, value=2))  # Ends right at 0.5 s.
    self.recorder.add_audio(_tone(3, value=3))  # Queued for 0.5-0.8 s.
    self._at(0.5)
    self.recorder.interrupt()

    self._at(0.6)
    self.recorder.add_audio(_tone(4, value=4))  # Would play 0.6-1.0 s.
    self.recorder.add_audio(_tone(2, value=9))  # Queued for 1.0-1.2 s.
    self._at(0.8)
    self.recorder.interrupt()

    self._at(0.9)
    self.recorder.add_audio(_tone(1, value=5))  # New reply after the cut.

    out = _samples(self.recorder.render(duration_s=1.0))

    self.assertEqual(out[:12], [1, 1, 2, 2, 2, 0, 4, 4, 0, 5, 0, 0])
    self.assertEqual(
        [
            (e["t_sec"], e["type"])
            for e in self.recorder.events
            if e["type"] == "interrupted"
        ],
        [(0.5, "interrupted"), (0.8, "interrupted")],
    )

  def test_output_covers_the_tape_plus_tail(self):
    # Arrival right at `duration_s + TAIL_S` in isolation (`cursor < n`).
    self._at(1.0 + schemas.TAIL_S - 0.3)
    self.recorder.add_audio(_tone(1, value=7))
    self._at(1.0 + schemas.TAIL_S)
    self.recorder.add_audio(_tone(2, value=2))

    with self.assertLogs(level="WARNING") as logs:
      out = _samples(self.recorder.render(duration_s=1.0))

    self.assertLen(out, round((1.0 + schemas.TAIL_S) * _RATE))
    self.assertEqual(out[-3:], [7, 0, 0])
    self.assertIn("Dropped 2 model audio samples", logs.output[0])

    # Burst starting inside the tail is kept up to the end, then truncated.
    self._at(0.0)
    late = recorder_lib.Recorder(_RATE, clock=self.clock)
    late.start()
    self._at(1.0 + schemas.TAIL_S - 0.1)
    late.add_audio(_tone(5))
    self._at(1.0 + schemas.TAIL_S + 0.5)
    late.add_audio(_tone(3, value=3))

    with self.assertLogs(level="WARNING") as logs:
      late_out = _samples(late.render(duration_s=1.0))

    self.assertEqual(late_out[-1], 1)
    self.assertIn("Dropped 7 model audio samples", logs.output[0])

  def test_write_produces_a_valid_rollout(self):
    rollout_dir = os.path.join(self.create_tempdir().full_path, "tape")
    self._at(0.1)
    self.recorder.add_audio(_tone(2))
    self.recorder.log("output_transcription", text="hi")

    self.recorder.write(rollout_dir, duration_s=1.0)
    self._at(0.2)
    self.recorder.log("turn_complete")
    self.recorder.write(rollout_dir, duration_s=1.0)

    self.assertEmpty(validation.rollout_dir_errors(rollout_dir))
    info = audio_io.read_wav_info(os.path.join(rollout_dir, "output.wav"))
    self.assertEqual(info.sample_rate, _RATE)
    with open(os.path.join(rollout_dir, "events.jsonl")) as f:
      events = [json.loads(line) for line in f]
    self.assertEqual(
        [(e["t_sec"], e["type"]) for e in events],
        [
            (0.1, "audio"),
            (0.1, "output_transcription"),
            (0.2, "turn_complete"),
        ],
    )

    def fail_mid_write(tmp_path: str) -> None:
      with open(tmp_path, "wt", encoding="utf-8") as f:
        f.write("partial")
      raise OSError("disk full")

    events_path = os.path.join(rollout_dir, "events.jsonl")
    with self.assertRaisesRegex(OSError, "disk full"):
      recorder_lib._write_atomic(events_path, fail_mid_write)
    self.assertEqual(
        sorted(os.listdir(rollout_dir)), ["events.jsonl", "output.wav"]
    )
    with open(events_path) as f:
      self.assertLen(f.readlines(), 3)

  def test_clock_reads_zero_until_started(self):
    # Events before the tape starts (e.g. failed connects) are logged at t=0.
    self.assertEqual(recorder_lib.Recorder(_RATE).now(), 0.0)
    self._at(-0.5)
    self.assertEqual(self.recorder.now(), 0.0)

  def test_validates_inputs_and_protects_event_headers(self):
    for bad_rate in (0, -16000):
      with self.assertRaisesRegex(ValueError, "sample_rate"):
        recorder_lib.Recorder(bad_rate)
    with self.assertRaisesRegex(ValueError, "even"):
      self.recorder.add_audio(b"\x01")
    with self.assertRaisesRegex(ValueError, "duration_s"):
      self.recorder.render(-0.1)

    self.recorder.add_audio(b"")
    self.assertEmpty(self.recorder.events)

    self._at(0.4)
    self.recorder.log("custom", t_sec=999.0, type="spoofed", detail="ok")
    self.assertEqual(
        self.recorder.events,
        [{"detail": "ok", "t_sec": 0.4, "type": "custom"}],
    )


if __name__ == "__main__":
  absltest.main()
