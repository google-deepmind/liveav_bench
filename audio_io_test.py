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

"""Tests for the WAV helpers."""

import array
import math
import os
import sys

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import audio_io

_SAMPLE_RATE = 16000


def _pcm(samples: list[int]) -> bytes:
  data = array.array("h", samples)
  if sys.byteorder == "big":
    data.byteswap()
  return data.tobytes()


class DbfsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("full_scale", 32767, 0.0),
      ("half_scale", 16384, 20 * math.log10(0.5)),
      ("voice_threshold", 33, -60.0),
  )
  def test_constant_signal_level(self, amplitude, expected_dbfs):
    samples = array.array("h", [amplitude, -amplitude] * 100)

    self.assertAlmostEqual(audio_io.dbfs(samples), expected_dbfs, delta=0.1)

  def test_silence_and_empty_are_the_floor(self):
    self.assertEqual(audio_io.dbfs(array.array("h", [0] * 10)), -120.0)
    self.assertEqual(audio_io.dbfs(array.array("h")), -120.0)


class ReadPcm16Test(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.path = os.path.join(self.create_tempdir().full_path, "a.wav")
    # One second: sample i has value i, so spans are easy to check.
    audio_io.write_pcm16(
        self.path, _pcm(list(range(_SAMPLE_RATE))), _SAMPLE_RATE
    )

  def test_round_trips_header(self):
    info = audio_io.read_wav_info(self.path)

    self.assertEqual(info, audio_io.WavInfo(_SAMPLE_RATE, 1, 2, _SAMPLE_RATE))
    self.assertEqual(info.duration_s, 1.0)

  def test_reads_the_requested_span(self):
    samples = audio_io.read_pcm16(self.path, 0.5, 0.5 + 3 / _SAMPLE_RATE)

    self.assertEqual(list(samples), [8000, 8001, 8002])

  def test_clips_spans_to_the_file(self):
    self.assertLen(audio_io.read_pcm16(self.path, -1.0, 0.001), 16)
    self.assertLen(audio_io.read_pcm16(self.path, 0.999, 5.0), 16)
    self.assertEmpty(audio_io.read_pcm16(self.path, 2.0, 3.0))

  def test_rejects_truncated_window_but_can_still_read_prefix(self):
    with open(self.path, "r+b") as f:
      f.truncate(os.path.getsize(self.path) - 2)
    prefix = audio_io.read_pcm16(self.path, 0, 2 / _SAMPLE_RATE)
    self.assertEqual(list(prefix), [0, 1])
    with self.assertRaisesRegex(ValueError, "truncated"):
      audio_io.window_dbfs(self.path, 1 - 1 / _SAMPLE_RATE, 1)

  def test_rejects_stereo(self):
    path = os.path.join(self.create_tempdir().full_path, "stereo.wav")
    import wave  # pylint: disable=g-import-not-at-top

    with wave.open(path, "wb") as f:
      f.setnchannels(2)
      f.setsampwidth(2)
      f.setframerate(_SAMPLE_RATE)
      f.writeframes(bytes(400))

    with self.assertRaisesRegex(ValueError, "must be mono 16-bit PCM"):
      audio_io.read_pcm16(path)

  def test_rejects_non_wav(self):
    path = self.create_tempfile("x.wav", content="not audio").full_path

    with self.assertRaisesRegex(ValueError, "is not a PCM WAV file"):
      audio_io.read_wav_info(path)


if __name__ == "__main__":
  absltest.main()
