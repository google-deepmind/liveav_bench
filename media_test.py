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

"""Tests for preparing tape audio and video for streaming."""

import array
import os
import shutil
import subprocess
import sys
from unittest import mock

from absl.testing import absltest

from liveav_bench import audio_io
from liveav_bench import media


def _ffmpeg_or_skip(test: absltest.TestCase) -> str:
  path = os.environ.get("LIVEAV_BENCH_FFMPEG") or shutil.which("ffmpeg")
  if not path:
    test.skipTest("ffmpeg is not installed")
  return path


def _minimal_jpeg(payload: bytes = b"") -> bytes:
  """Builds a valid marker-framed JPEG with optional APP0 payload."""
  app0 = b"\xff\xe0" + (len(payload) + 2).to_bytes(2, "big") + payload
  sos = b"\xff\xda\x00\x02\x11\xff\x00\xd9"
  return b"\xff\xd8" + app0 + sos + b"\xff\xd9"


def _write_video(ffmpeg: str, path: str, shades: list[int]) -> None:
  """Writes a 64x48 video showing one gray shade per second."""
  inputs = "".join(
      f"color=c=0x{s:02x}{s:02x}{s:02x}:s=64x48:d=1:r=10[v{i}];"
      for i, s in enumerate(shades)
  )
  concat = "".join(f"[v{i}]" for i in range(len(shades)))
  graph = f"{inputs}{concat}concat=n={len(shades)}:v=1:a=0"
  subprocess.run(
      [
          ffmpeg,
          "-nostdin",
          "-loglevel",
          "error",
          "-filter_complex",
          graph,
          "-pix_fmt",
          "yuv420p",
          path,
      ],
      stdin=subprocess.DEVNULL,
      check=True,
  )


def _gray_pixels(ffmpeg: str, jpeg: bytes) -> bytes:
  """Decodes a JPEG to 8-bit gray pixels."""
  return subprocess.run(
      [
          ffmpeg,
          "-loglevel",
          "error",
          "-i",
          "pipe:0",
          "-f",
          "rawvideo",
          "-pix_fmt",
          "gray",
          "pipe:1",
      ],
      input=jpeg,
      capture_output=True,
      check=True,
  ).stdout


class ResampleTest(absltest.TestCase):

  def test_24k_to_16k_keeps_duration_and_shape(self):
    ramp = array.array("h", range(0, 2400, 10))  # 240 samples of a ramp.

    out = media.resample(ramp, 24000, 16000)

    self.assertLen(out, 160)
    self.assertEqual(out[0], 0)
    self.assertEqual(out[1], 15)  # Halfway between input samples 1 and 2.
    self.assertEqual(list(out), sorted(out))

  def test_upsampling_interpolates_and_clamps_tail_samples(self):
    samples = array.array("h", [0, 300])

    out = media.resample(samples, 16000, 32000)

    self.assertEqual(list(out), [0, 150, 300, 300])
    self.assertEqual(
        list(media.resample(array.array("h", [10, 3]), 1, 2)), [10, 6, 3, 3]
    )
    self.assertEqual(list(media.resample(array.array("h", [7, 9]), 2, 1)), [7])

  def test_same_rate_and_empty_inputs_return_distinct_copies(self):
    samples = array.array("h", [1, 2, 3])
    same = media.resample(samples, 16000, 16000)
    self.assertEqual(same, samples)
    self.assertIsNot(same, samples)

    empty = array.array("h")
    resampled_empty = media.resample(empty, 24000, 16000)
    self.assertEqual(resampled_empty, empty)
    self.assertIsNot(resampled_empty, empty)

  def test_rejects_non_positive_sample_rates(self):
    samples = array.array("h", [1, 2])
    for src_rate, dst_rate in (
        (0, 0),
        (-16000, -16000),
        (0, 16000),
        (16000, 0),
    ):
      with self.subTest(src_rate=src_rate, dst_rate=dst_rate):
        with self.assertRaisesRegex(ValueError, "positive"):
          media.resample(samples, src_rate, dst_rate)


class AudioChunksTest(absltest.TestCase):

  def test_fixed_size_chunks_padded_with_silence(self):
    path = os.path.join(self.create_tempdir().full_path, "a.wav")
    # 0.1 s at 24 kHz -> 1600 samples at 16 kHz -> 2 chunks of 1024.
    audio_io.write_pcm16(path, b"\x01\x00" * 2400, 24000)

    chunks = media.audio_chunks(path)

    self.assertEqual([len(c) for c in chunks], [2 * media.CHUNK_SAMPLES] * 2)
    self.assertEqual(chunks[0][:2], b"\x01\x00")
    voiced_bytes = 2 * (1600 - media.CHUNK_SAMPLES)
    self.assertEqual(chunks[1][voiced_bytes - 2 : voiced_bytes], b"\x01\x00")
    self.assertEqual(
        chunks[1][voiced_bytes:], bytes(2 * media.CHUNK_SAMPLES - voiced_bytes)
    )

  def test_exact_multiple_adds_no_extra_chunk_and_preserves_little_endian(self):
    path = os.path.join(self.create_tempdir().full_path, "exact.wav")
    audio_io.write_pcm16(path, b"\x02\x00" * 1024, 16000)

    chunks = media.audio_chunks(path)
    self.assertEqual(chunks, [b"\x02\x00" * 1024])

    # Simulate a big-endian host where in-memory array("h") bytes are swapped.
    big_endian_samples = array.array("h", [0x0200] * 1024)
    with (
        mock.patch.object(
            audio_io, "read_pcm16", return_value=big_endian_samples
        ),
        mock.patch.object(sys, "byteorder", "big"),
    ):
      swapped = media.audio_chunks(path)
    self.assertEqual(swapped, [b"\x02\x00" * 1024])

  def test_rejects_non_positive_rate_or_chunk_samples(self):
    path = os.path.join(self.create_tempdir().full_path, "a.wav")
    audio_io.write_pcm16(path, b"\x01\x00", 1)
    self.assertEqual(
        media.audio_chunks(path, sample_rate=1, chunk_samples=1), [b"\x01\x00"]
    )
    with self.assertRaisesRegex(ValueError, "sample_rate must be positive"):
      media.audio_chunks(path, sample_rate=0)
    with self.assertRaisesRegex(ValueError, "chunk_samples must be positive"):
      media.audio_chunks(path, chunk_samples=0)
    with self.assertRaisesRegex(ValueError, "chunk_samples must be positive"):
      media.audio_chunks(path, chunk_samples=-10)


class FindFfmpegTest(absltest.TestCase):

  def test_prefers_env_then_path_or_raises(self):
    with (
        mock.patch.dict(
            os.environ, {"LIVEAV_BENCH_FFMPEG": "/custom/ffmpeg"}, clear=True
        ),
        mock.patch.object(shutil, "which", return_value="/usr/bin/ffmpeg"),
    ):
      self.assertEqual(media.find_ffmpeg(), "/custom/ffmpeg")

    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(shutil, "which", return_value="/usr/bin/ffmpeg"),
    ):
      self.assertEqual(media.find_ffmpeg(), "/usr/bin/ffmpeg")

    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(shutil, "which", return_value=None),
    ):
      with self.assertRaisesRegex(
          FileNotFoundError, "ffmpeg not found.*LIVEAV_BENCH_FFMPEG"
      ):
        media.find_ffmpeg()


class SplitJpegsTest(absltest.TestCase):

  def test_splits_mjpeg_preserving_embedded_metadata_and_stuffed_scans(self):
    # APP1 thumbnail embeds a nested SOI..EOI, plus 0xFFFF fill, TEM (0xFF01),
    # standalone RST markers, and SOS scan data with 0xFF00, RST, and fill.
    first = (
        b"\xff\xd8"
        b"\xff\xff\xe1\x00\x06\xff\xd8\xff\xd9"
        b"\xff\x01\xff\xd0\xff\xd7"
        b"\xff\xda\x00\x02\xaa\xff\xff\x00\xd9\xff\xd0\xff\xd7\xbb"
        b"\xff\xff\xd9"
    )
    second = _minimal_jpeg(b"frame2")
    corrupt_prefix = b"\xff\xd8garbage\xff\xd9\xff\xd8\xff\xd8"
    truncated_tail = b"\xff\xd8\xff\xda\x00\x02\xaa\xbb"

    stream = corrupt_prefix + first + second + truncated_tail

    self.assertEqual(media.split_jpegs(stream), [first, second])
    self.assertEqual(
        media.split_jpegs(b"\xff\xd8\xff\xff\xd9"), [b"\xff\xd8\xff\xff\xd9"]
    )
    for invalid in (
        b"\xff\xd8\xff",
        b"\xff\xd8\xff\x00\x00\x02\xff\xd9",
        b"\xff\xd8\xff\xd8\x00\x02\xff\xd9",
        b"\xff\xd8\xff\xe0\x00",
        b"\xff\xd8\xff\xe0\x00\x01\xff\xd9",
        b"\xff\xd8\xff\xe0\x00\x02",
        b"\xff\xd8\xff\xda\x00\x01\xff\xd9",
        b"\xff\xd8\xff\xda\x00\x02\xaa\xff",
        b"\xff\xd8\xff\xda\x00\x02\xff\xd8\xaa\xff\xd9",
    ):
      with self.subTest(invalid=invalid):
        self.assertEqual(media.split_jpegs(invalid), [])


class HermeticVideoAndLoadMediaTest(absltest.TestCase):
  """Exercises `video_frames` and `load_media` hermetically without ffmpeg."""

  def setUp(self):
    super().setUp()
    self.tempdir = self.create_tempdir().full_path
    self.wav_path = os.path.join(self.tempdir, "input.wav")
    audio_io.write_pcm16(self.wav_path, b"\x03\x00" * 1024, 16000)
    self.mp4_path = os.path.join(self.tempdir, "input.mp4")
    with open(self.mp4_path, "wb") as f:
      f.write(b"fake-mp4")
    self._mjpeg = (
        _minimal_jpeg(b"f0") + _minimal_jpeg(b"f1") + _minimal_jpeg(b"f2")
    )
    self.calls: list[list[str]] = []

  def _fake_run(
      self, command, *, stdin=None, capture_output=False, check=False
  ):
    self.assertEqual(stdin, subprocess.DEVNULL)
    self.assertTrue(capture_output)
    self.calls.append(list(command))
    src = command[command.index("-i") + 1]
    if not os.path.isfile(src):
      stderr = b"No such file\n" if capture_output else None
      if check:
        raise subprocess.CalledProcessError(
            1, command, output=b"" if capture_output else None, stderr=stderr
        )
      return subprocess.CompletedProcess(
          command, returncode=1, stdout=b"", stderr=stderr
      )
    return subprocess.CompletedProcess(
        command,
        returncode=0,
        stdout=self._mjpeg if capture_output else None,
        stderr=b"" if capture_output else None,
    )

  def test_video_frames_validates_args_and_maps_timestamps(self):
    with self.assertRaisesRegex(ValueError, "fps must be positive"):
      media.video_frames(self.mp4_path, fps=0, ffmpeg="/fake/ffmpeg")
    with self.assertRaisesRegex(ValueError, "max_side must be at least 2"):
      media.video_frames(self.mp4_path, max_side=1, ffmpeg="/fake/ffmpeg")

    with mock.patch.object(subprocess, "run", side_effect=self._fake_run):
      with self.assertRaisesRegex(ValueError, "No such file"):
        media.video_frames(
            os.path.join(self.tempdir, "missing.mp4"), ffmpeg="/fake/ffmpeg"
        )
      frames = media.video_frames(
          self.mp4_path,
          fps=3.0,
          max_side=2,
          quality=6,
          ffmpeg="/fake/ffmpeg",
      )

    self.assertEqual([f.t_s for f in frames], [0.0, 0.333, 0.667])
    self.assertEqual(frames[1].jpeg, _minimal_jpeg(b"f1"))
    expected_vf = (
        "fps=3.0,scale='if(gt(iw,ih),min(2,iw),-2)'"
        ":'if(gt(iw,ih),-2,min(2,ih))'"
    )
    self.assertEqual(
        self.calls[-1],
        [
            "/fake/ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            self.mp4_path,
            "-vf",
            expected_vf,
            "-f",
            "image2pipe",
            "-c:v",
            "mjpeg",
            "-q:v",
            "6",
            "pipe:1",
        ],
    )

  def test_load_media_handles_video_and_audio_only_modes(self):
    with (
        mock.patch.dict(
            os.environ, {"LIVEAV_BENCH_FFMPEG": "/env/ffmpeg"}, clear=False
        ),
        mock.patch.object(subprocess, "run", side_effect=self._fake_run),
    ):
      with_video = media.load_media(self.wav_path, self.mp4_path, fps=2.0)
      audio_only = media.load_media(self.wav_path, None)
      with self.assertRaisesRegex(ValueError, "ffmpeg could not read ''"):
        media.load_media(self.wav_path, "")

    self.assertEqual(with_video.chunk_s, 0.064)
    self.assertLen(with_video.audio_chunks, 1)
    self.assertEqual([f.t_s for f in with_video.frames], [0.0, 0.5, 1.0])
    self.assertEqual(audio_only.frames, [])
    self.assertEqual(self.calls[0][0], "/env/ffmpeg")


class VideoFramesTest(absltest.TestCase):
  """Runs the real ffmpeg; skipped where it is not installed."""

  def setUp(self):
    super().setUp()
    self.ffmpeg = _ffmpeg_or_skip(self)
    self.video = os.path.join(self.create_tempdir().full_path, "v.mp4")

  def test_one_jpeg_per_second_showing_that_second(self):
    _write_video(self.ffmpeg, self.video, [0, 120, 240])

    frames = media.video_frames(self.video, fps=1.0, ffmpeg=self.ffmpeg)

    self.assertEqual([f.t_s for f in frames], [0.0, 1.0, 2.0])
    for frame, shade in zip(frames, [0, 120, 240], strict=True):
      pixels = _gray_pixels(self.ffmpeg, frame.jpeg)
      self.assertAlmostEqual(sum(pixels) / len(pixels), shade, delta=10)

  def test_frames_are_scaled_down_keeping_aspect(self):
    _write_video(self.ffmpeg, self.video, [100])

    frames = media.video_frames(self.video, max_side=32, ffmpeg=self.ffmpeg)

    self.assertLen(_gray_pixels(self.ffmpeg, frames[0].jpeg), 32 * 24)

  def test_unreadable_video(self):
    with open(self.video, "w", encoding="utf-8") as f:
      f.write("not a video")

    with self.assertRaisesRegex(ValueError, "ffmpeg could not read"):
      media.video_frames(self.video, ffmpeg=self.ffmpeg)


if __name__ == "__main__":
  absltest.main()
