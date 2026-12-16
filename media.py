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

"""Prepares a tape's audio and video for streaming to a live model.

Audio is sent as 16 kHz mono 16-bit PCM, the input rate live APIs accept, in
1024-sample (64 ms) chunks in real time. Video is sampled at a fixed rate (1
frame per second by default) and sent as JPEG frames. Everything is decoded
before streaming starts, so decoding never delays the real-time loop.

Video frames are extracted with a user-installed `ffmpeg` command-line tool:
the executable named by `LIVEAV_BENCH_FFMPEG`, else `ffmpeg` on PATH.
"""

from __future__ import annotations

import array
from collections.abc import Sequence
import dataclasses
import os
import shutil
import subprocess
import sys

from liveav_bench import audio_io

SEND_SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1024  # 64 ms at 16 kHz.
FRAME_FPS = 1.0
FRAME_MAX_SIDE = 768


@dataclasses.dataclass(frozen=True)
class Frame:
  """A video frame to send at `t_s` seconds after the tape starts.

  Attributes:
    t_s: Timestamp on the tape clock in seconds.
    jpeg: Encoded JPEG image bytes.
  """

  t_s: float
  jpeg: bytes


@dataclasses.dataclass(frozen=True)
class Media:
  """Everything streamed for one tape.

  Attributes:
    audio_chunks: 16-bit PCM chunks at `sample_rate`, all `chunk_samples` long
      (the last one padded with silence).
    sample_rate: Sample rate of `audio_chunks`.
    chunk_samples: Samples per chunk.
    frames: Video frames in time order; empty for audio-only runs.
  """

  audio_chunks: Sequence[bytes]
  sample_rate: int
  chunk_samples: int
  frames: Sequence[Frame]

  @property
  def chunk_s(self) -> float:
    """Duration of one audio chunk in seconds."""
    return self.chunk_samples / self.sample_rate


def resample(
    samples: array.array[int], src_rate: int, dst_rate: int
) -> array.array[int]:
  """Linearly resamples 16-bit samples from `src_rate` to `dst_rate`.

  Args:
    samples: Input 16-bit signed PCM samples.
    src_rate: Input sample rate in Hz (must be positive).
    dst_rate: Output sample rate in Hz (must be positive).

  Returns:
    A new `array.array("h")` holding the resampled 16-bit PCM samples.

  Raises:
    ValueError: If `src_rate` or `dst_rate` is not positive.
  """
  if src_rate <= 0 or dst_rate <= 0:
    raise ValueError(
        f"Sample rates must be positive, got {src_rate} -> {dst_rate}."
    )
  if src_rate == dst_rate:
    return array.array("h", samples)
  n_out = len(samples) * dst_rate // src_rate
  step = src_rate / dst_rate
  last = len(samples) - 1
  out = array.array("h", bytes(2 * n_out))
  for i in range(n_out):
    pos = i * step
    j = int(pos)
    if j >= last:
      out[i] = samples[last]
      continue
    frac = pos - j
    out[i] = round(samples[j] + (samples[j + 1] - samples[j]) * frac)
  return out


def audio_chunks(
    wav_path: str,
    *,
    sample_rate: int = SEND_SAMPLE_RATE,
    chunk_samples: int = CHUNK_SAMPLES,
) -> list[bytes]:
  """Reads a mono 16-bit WAV file as fixed-size PCM chunks at `sample_rate`.

  Args:
    wav_path: Path to a mono 16-bit PCM WAV file.
    sample_rate: Target sample rate in Hz (must be positive).
    chunk_samples: Samples per output chunk (must be positive).

  Returns:
    Little-endian 16-bit PCM byte chunks, with the final chunk zero-padded if
    needed.

  Raises:
    ValueError: If `sample_rate` or `chunk_samples` is not positive, or if
      `wav_path` is not a readable mono 16-bit PCM WAV file.
  """
  if sample_rate <= 0:
    raise ValueError(f"sample_rate must be positive, got {sample_rate}.")
  if chunk_samples <= 0:
    raise ValueError(f"chunk_samples must be positive, got {chunk_samples}.")
  info = audio_io.read_wav_info(wav_path)
  samples = resample(
      audio_io.read_pcm16(wav_path), info.sample_rate, sample_rate
  )
  pad = -len(samples) % chunk_samples
  samples.extend([0] * pad)
  if sys.byteorder == "big":  # The wire format is little-endian.
    samples.byteswap()
  data = samples.tobytes()
  size = 2 * chunk_samples
  return [data[i : i + size] for i in range(0, len(data), size)]


def find_ffmpeg() -> str:
  """Returns the path of an `ffmpeg` executable.

  Raises:
    FileNotFoundError: If none is found.
  """
  path = os.environ.get("LIVEAV_BENCH_FFMPEG") or shutil.which("ffmpeg")
  if path:
    return path
  raise FileNotFoundError(
      "ffmpeg not found: install ffmpeg and add it to PATH, or set"
      " LIVEAV_BENCH_FFMPEG to its path."
  )


_SOI = b"\xff\xd8"


def _jpeg_end(stream: bytes, start: int) -> int:
  """Returns the byte offset right after the JPEG starting at `start`, or -1."""
  n = len(stream)
  i = start + len(_SOI)
  in_scan = False
  while i < n - 1:
    if in_scan:
      ff = stream.find(b"\xff", i)
      if ff == -1 or ff + 1 >= n:
        return -1
      marker = stream[ff + 1]
      if marker == 0x00 or 0xD0 <= marker <= 0xD7:
        i = ff + 2
        continue
      if marker == 0xFF:
        i = ff + 1
        continue
      in_scan = False
      i = ff
    if stream[i] != 0xFF:
      return -1
    marker = stream[i + 1]
    if marker == 0xFF:
      i += 1
      continue
    if marker == 0xD9:
      return i + 2
    if marker == 0x01 or 0xD0 <= marker <= 0xD7:
      i += 2
      continue
    if marker in (0x00, 0xD8):
      return -1
    seg_len = int.from_bytes(stream[i + 2 : i + 4], "big")
    if seg_len < 2:
      return -1
    i += 2 + seg_len
    if marker == 0xDA:
      in_scan = True
  return -1


def split_jpegs(stream: bytes) -> list[bytes]:
  """Splits concatenated JPEG images (an MJPEG stream) into single images."""
  images = []
  start = stream.find(_SOI)
  while start != -1:
    end = _jpeg_end(stream, start)
    if end == -1:
      start = stream.find(_SOI, start + len(_SOI))
    else:
      images.append(stream[start:end])
      start = stream.find(_SOI, end)
  return images


def video_frames(
    mp4_path: str,
    *,
    fps: float = FRAME_FPS,
    max_side: int = FRAME_MAX_SIDE,
    quality: int = 3,
    ffmpeg: str | None = None,
) -> list[Frame]:
  """Samples JPEG frames from a video, one every `1 / fps` seconds.

  Frame `k` shows the video at `k / fps` seconds (ffmpeg's `fps` filter).

  Args:
    mp4_path: The video.
    fps: Frames per second to keep (must be positive).
    max_side: Frames are scaled down so neither side exceeds this (at least 2).
    quality: ffmpeg JPEG quality (`-q:v`), 2 (best) to 31.
    ffmpeg: Path of the ffmpeg executable; found with `find_ffmpeg` if None.

  Returns:
    The frames, in time order.

  Raises:
    FileNotFoundError: If the `ffmpeg` executable cannot be found.
    ValueError: If `fps` or `max_side` is invalid, or if ffmpeg cannot read the
      video.
  """
  if fps <= 0:
    raise ValueError(f"fps must be positive, got {fps}.")
  if max_side < 2:
    raise ValueError(f"max_side must be at least 2, got {max_side}.")
  scale = (
      f"scale='if(gt(iw,ih),min({max_side},iw),-2)'"
      f":'if(gt(iw,ih),-2,min({max_side},ih))'"
  )
  command = [
      ffmpeg or find_ffmpeg(),
      "-nostdin",
      "-hide_banner",
      "-loglevel",
      "error",
      "-i",
      mp4_path,
      "-vf",
      f"fps={fps},{scale}",
      "-f",
      "image2pipe",
      "-c:v",
      "mjpeg",
      "-q:v",
      str(quality),
      "pipe:1",
  ]
  # Without -nostdin and a closed stdin, ffmpeg reads the terminal and stops
  # (SIGTTIN) when run from a background process group.
  result = subprocess.run(
      command, stdin=subprocess.DEVNULL, capture_output=True, check=False
  )
  if result.returncode != 0:
    raise ValueError(
        f"ffmpeg could not read {mp4_path!r}:"
        f" {result.stderr.decode(errors='replace').strip()}"
    )
  return [
      Frame(t_s=round(k / fps, 3), jpeg=jpeg)
      for k, jpeg in enumerate(split_jpegs(result.stdout))
  ]


def load_media(
    audio_path: str,
    video_path: str | None,
    *,
    fps: float = FRAME_FPS,
) -> Media:
  """Prepares a tape's audio chunks and (unless `video_path` is None) frames."""
  return Media(
      audio_chunks=audio_chunks(audio_path),
      sample_rate=SEND_SAMPLE_RATE,
      chunk_samples=CHUNK_SAMPLES,
      frames=video_frames(video_path, fps=fps)
      if video_path is not None
      else [],
  )
