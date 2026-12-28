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

"""Minimal WAV helpers for tapes and rollouts, using only the standard library.

Tapes and rollouts use 16-bit PCM WAV files. These helpers read their header,
measure the loudness of a span (to check that a piece's voiced bounds land on
speech), and write mono 16-bit files.
"""

from __future__ import annotations

import array
import dataclasses
import math
import os
import sys
import wave

_SAMPLE_WIDTH_BYTES = 2
_FULL_SCALE = 32768.0
_SILENCE_DBFS = -120.0


@dataclasses.dataclass(frozen=True)
class WavInfo:
  """Header of a WAV file.

  Attributes:
    sample_rate: Samples per second.
    channels: Number of channels.
    sample_width: Bytes per sample.
    num_frames: Number of samples per channel.
  """

  sample_rate: int
  channels: int
  sample_width: int
  num_frames: int

  @property
  def duration_s(self) -> float:
    """Length of the audio in seconds."""
    return self.num_frames / self.sample_rate if self.sample_rate else 0.0


def read_wav_info(path: str) -> WavInfo:
  """Returns the header of the WAV file at `path`.

  Args:
    path: The WAV file.

  Raises:
    ValueError: If the file is not a readable PCM WAV file.
  """
  try:
    with wave.open(path, "rb") as f:
      return WavInfo(
          sample_rate=f.getframerate(),
          channels=f.getnchannels(),
          sample_width=f.getsampwidth(),
          num_frames=f.getnframes(),
      )
  except (wave.Error, EOFError, OSError) as e:
    raise ValueError(
        f"{os.path.basename(path)} is not a PCM WAV file: {e}"
    ) from e


def read_pcm16(
    path: str, start_s: float = 0.0, end_s: float | None = None
) -> array.array[int]:
  """Returns the mono 16-bit samples of `path` in `[start_s, end_s)`.

  Args:
    path: A mono 16-bit PCM WAV file.
    start_s: Start of the span; clipped to the file.
    end_s: End of the span; defaults to the end of the file.

  Returns:
    An `array.array("h")` of samples.

  Raises:
    ValueError: If the file is not mono 16-bit PCM or the span is truncated.
  """
  info = read_wav_info(path)
  if info.channels != 1 or info.sample_width != _SAMPLE_WIDTH_BYTES:
    raise ValueError(
        f"{os.path.basename(path)} must be mono 16-bit PCM, got"
        f" {info.channels} channel(s) of {8 * info.sample_width}-bit samples."
    )
  first = min(max(0, round(start_s * info.sample_rate)), info.num_frames)
  last = info.num_frames if end_s is None else round(end_s * info.sample_rate)
  last = min(max(first, last), info.num_frames)
  with wave.open(path, "rb") as f:
    f.setpos(first)
    raw = f.readframes(last - first)
  if len(raw) != (last - first) * _SAMPLE_WIDTH_BYTES:
    raise ValueError(
        f"{os.path.basename(path)} has truncated PCM data in frames"
        f" [{first}, {last})."
    )
  samples = array.array("h")
  samples.frombytes(raw)
  if sys.byteorder == "big":  # WAV samples are little-endian.
    samples.byteswap()
  return samples


def dbfs(samples: array.array[int]) -> float:
  """Returns the RMS level of 16-bit `samples` in dBFS (-120 if empty)."""
  if not samples:
    return _SILENCE_DBFS
  mean_square = sum(s * s for s in samples) / len(samples)
  rms = math.sqrt(mean_square) / _FULL_SCALE
  return 20.0 * math.log10(rms) if rms > 0 else _SILENCE_DBFS


def window_dbfs(path: str, start_s: float, end_s: float) -> float:
  """Returns the RMS level of `path` in `[start_s, end_s)`, in dBFS."""
  return dbfs(read_pcm16(path, start_s, end_s))


def write_pcm16(path: str, pcm: bytes, sample_rate: int) -> None:
  """Writes little-endian mono 16-bit `pcm` bytes as a WAV file."""
  parent = os.path.dirname(path)
  if parent:
    os.makedirs(parent, exist_ok=True)
  with wave.open(path, "wb") as f:
    f.setnchannels(1)
    f.setsampwidth(_SAMPLE_WIDTH_BYTES)
    f.setframerate(sample_rate)
    f.writeframes(pcm)
