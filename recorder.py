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

"""Records a model's streamed reply on the tape's wall clock.

Live APIs send audio in bursts, usually faster than real time. To score timing,
`output.wav` must instead show the model's speech where a listener would have
heard it: sample 0 is the moment the tape started streaming. `Recorder` places
each audio chunk at the later of its arrival time and the end of the audio
already queued (so bursts play back to back), and an interruption drops
whatever was queued but not yet heard, as a speaker would. Placement is
computed from timestamps rather than a real-time playback loop, so it is
deterministic and easy to test.

The output keeps a tail after the tape ends (`schemas.TAIL_S`), so late replies
are not lost.

Every event is also logged with its time (`t_sec`) for `events.jsonl`.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import json
import logging
import os
import tempfile
import time
from typing import Any

from liveav_bench import audio_io
from liveav_bench import schemas

_BYTES_PER_SAMPLE = 2


def _write_atomic(path: str, write_fn: Callable[[str], None]) -> None:
  """Calls `write_fn` on a sibling temp file, then atomically renames it."""
  parent = os.path.dirname(os.path.abspath(path))
  os.makedirs(parent, exist_ok=True)
  fd, tmp_path = tempfile.mkstemp(
      prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=parent
  )
  os.close(fd)
  try:
    write_fn(tmp_path)
    os.replace(tmp_path, path)
  except BaseException:
    if os.path.exists(tmp_path):
      os.remove(tmp_path)
    raise


@dataclasses.dataclass
class _Segment:
  start: int  # First sample on the tape clock.
  pcm: bytes


class Recorder:
  """Collects model audio and events against the tape's clock.

  Not thread-safe; call from a single thread or `asyncio` event loop.

  Attributes:
    sample_rate: Sample rate of the model's 16-bit mono PCM audio.
    events: Logged events, each a dict with `t_sec` and `type`.
  """

  def __init__(
      self,
      sample_rate: int,
      clock: Callable[[], float] = time.monotonic,
  ):
    """Initializes the recorder.

    Args:
      sample_rate: Sample rate of the model's audio.
      clock: Returns the current time in seconds; injectable for tests.
    """
    if sample_rate <= 0:
      raise ValueError(f"sample_rate must be positive, got {sample_rate}.")
    self.sample_rate = sample_rate
    self.events: list[dict[str, Any]] = []
    self._clock = clock
    self._t0: float | None = None
    self._segments: list[_Segment] = []
    self._cursor = 0  # Sample where the next chunk can start playing.

  def start(self) -> None:
    """Marks the moment the tape starts streaming (t = 0)."""
    self._t0 = self._clock()

  def now(self) -> float:
    """Seconds since `start()`; 0 until it is called."""
    if self._t0 is None:
      return 0.0
    return max(0.0, self._clock() - self._t0)

  def _log_at(self, t_s: float, event_type: str, /, **fields: Any) -> None:
    self.events.append({**fields, "t_sec": round(t_s, 4), "type": event_type})

  def log(self, event_type: str, /, **fields: Any) -> None:
    """Logs an event at the current time."""
    self._log_at(self.now(), event_type, **fields)

  def add_audio(self, pcm: bytes) -> None:
    """Queues a chunk of model audio that just arrived."""
    if len(pcm) % _BYTES_PER_SAMPLE != 0:
      raise ValueError(
          f"16-bit PCM byte length must be even, got {len(pcm)} bytes."
      )
    if not pcm:
      return
    now_s = self.now()
    arrival = round(now_s * self.sample_rate)
    start = max(arrival, self._cursor)
    self._segments.append(_Segment(start, pcm))
    self._cursor = start + len(pcm) // _BYTES_PER_SAMPLE
    self._log_at(
        now_s,
        "audio",
        bytes=len(pcm),
        play_at_s=round(start / self.sample_rate, 4),
    )

  def interrupt(self) -> None:
    """Drops queued audio that would play after now (the model was cut off)."""
    now_s = self.now()
    now = round(now_s * self.sample_rate)
    kept = []
    for segment in self._segments:
      if segment.start >= now:
        continue
      end = segment.start + len(segment.pcm) // _BYTES_PER_SAMPLE
      if end > now:
        segment = _Segment(
            segment.start,
            segment.pcm[: (now - segment.start) * _BYTES_PER_SAMPLE],
        )
      kept.append(segment)
    self._segments = kept
    self._cursor = min(self._cursor, now)
    self._log_at(now_s, "interrupted")

  def render(self, duration_s: float) -> bytes:
    """Returns the model audio as 16-bit PCM covering the tape plus its tail."""
    if duration_s < 0:
      raise ValueError(f"duration_s must be non-negative, got {duration_s}.")
    n = round((duration_s + schemas.TAIL_S) * self.sample_rate)
    out = bytearray(n * _BYTES_PER_SAMPLE)
    dropped = 0
    for segment in self._segments:
      total = len(segment.pcm) // _BYTES_PER_SAMPLE
      if segment.start >= n:
        dropped += total
        continue
      kept = min(total, n - segment.start)
      dropped += total - kept
      pcm = segment.pcm[: kept * _BYTES_PER_SAMPLE]
      offset = segment.start * _BYTES_PER_SAMPLE
      out[offset : offset + len(pcm)] = pcm
    if dropped:
      logging.warning(
          "Dropped %d model audio samples past %.2fs tape + %.2fs tail.",
          dropped,
          duration_s,
          schemas.TAIL_S,
      )
    return bytes(out)

  def write(self, rollout_dir: str, duration_s: float) -> None:
    """Writes `output.wav` and `events.jsonl` into `rollout_dir`."""
    pcm = self.render(duration_s)
    wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
    events_path = os.path.join(rollout_dir, schemas.EVENTS_FILENAME)

    def write_wav(tmp_path: str) -> None:
      audio_io.write_pcm16(tmp_path, pcm, self.sample_rate)

    def write_events(tmp_path: str) -> None:
      with open(tmp_path, "wt", encoding="utf-8") as f:
        for event in self.events:
          f.write(json.dumps(event, ensure_ascii=False) + "\n")

    _write_atomic(wav_path, write_wav)
    _write_atomic(events_path, write_events)
