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

"""A scripted live client for tests and offline dry runs.

`MockClient` replays a fixed list of server events at given times after each
session opens and records everything it was sent, so inference can be tested
without network access or API keys.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import time
from typing import Any

from liveav_bench.clients import base

# One session's script: (seconds after the session opens, event).
Script = Sequence[tuple[float, base.ServerEvent]]


@dataclasses.dataclass
class SentLog:
  """What one mock session received.

  Attributes:
    resume_handle: The handle the session was opened with.
    audio_chunks: User audio chunks sent, in order.
    frame_jpegs: Video frame JPEGs sent, in order.
    audio_ended: Whether `end_audio` was called.
  """

  resume_handle: str | None = None
  audio_chunks: list[bytes] = dataclasses.field(default_factory=list)
  frame_jpegs: list[bytes] = dataclasses.field(default_factory=list)
  audio_ended: bool = False

  @property
  def audio_bytes(self) -> int:
    """Total user audio bytes sent."""
    return sum(len(chunk) for chunk in self.audio_chunks)

  @property
  def frames(self) -> int:
    """Number of video frames sent."""
    return len(self.frame_jpegs)


class _MockSession(base.LiveSession):
  """Replays one script."""

  def __init__(self, script: Script, log: SentLog, speed: float):
    self._script = script
    self._log = log
    self._speed = speed
    self._t0 = time.monotonic()

  async def send_audio(self, pcm: bytes, sample_rate: int) -> None:
    del sample_rate
    self._log.audio_chunks.append(pcm)

  async def send_frame(self, jpeg: bytes) -> None:
    self._log.frame_jpegs.append(jpeg)

  async def end_audio(self) -> None:
    self._log.audio_ended = True

  async def receive(self) -> AsyncIterator[base.ServerEvent]:
    for t, event in self._script:
      elapsed = (time.monotonic() - self._t0) * self._speed
      if t > elapsed:
        await asyncio.sleep((t - elapsed) / self._speed)
      yield event
    # Like a real session, stay open (silent) until the client closes it.
    await asyncio.Event().wait()


class MockClient(base.LiveClient):
  """Replays one script per session.

  Attributes:
    sessions: One `SentLog` per opened session, in order.
  """

  name = "mock"
  output_sample_rate = 24000

  def __init__(self, scripts: Sequence[Script] = ((),), speed: float = 1.0):
    """Initializes the client.

    Args:
      scripts: The script for each session in order; the last one repeats if
        more sessions are opened. Must not be empty.
      speed: Time scale shared with inference (`speed=10` plays a script ten
        times faster), so tests run quickly. Must be positive.

    Raises:
      ValueError: If `scripts` is empty or `speed` is not positive.
    """
    self._scripts = list(scripts)
    if not self._scripts:
      raise ValueError("scripts must not be empty.")
    if speed <= 0:
      raise ValueError(f"speed must be positive, got {speed}.")
    self._speed = speed
    self.sessions: list[SentLog] = []

  @contextlib.asynccontextmanager
  async def connect(
      self, resume_handle: str | None = None
  ) -> AsyncIterator[base.LiveSession]:
    index = min(len(self.sessions), len(self._scripts) - 1)
    log = SentLog(resume_handle=resume_handle)
    self.sessions.append(log)
    yield _MockSession(self._scripts[index], log, self._speed)

  def describe(self) -> Mapping[str, Any]:
    return {"client": self.name, "scripts": len(self._scripts)}


def tone(seconds: float, sample_rate: int = 24000) -> bytes:
  """Returns a constant non-silent PCM chunk, handy as fake model speech."""
  return (1000).to_bytes(2, "little", signed=True) * round(
      seconds * sample_rate
  )


def reply(
    at_s: float, seconds: float
) -> Iterator[tuple[float, base.ServerEvent]]:
  """Yields a script fragment: the model speaks for `seconds` from `at_s`."""
  yield at_s, base.ServerEvent(base.OUTPUT_TRANSCRIPT, text="okay")
  yield at_s, base.ServerEvent(base.AUDIO, audio=tone(seconds))
  yield at_s, base.ServerEvent(base.TURN_COMPLETE)
