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

"""The interface every live-model client implements.

A client opens sessions with one live API. Inference streams the tape's audio
chunks and video frames into the session in real time and reads back
`ServerEvent`s; the client only translates between the API's wire format and
these few calls, so adding an API means writing one small class.
"""

from __future__ import annotations

import abc
from collections.abc import AsyncIterator, Mapping
import contextlib
import dataclasses
from typing import Any

# `ServerEvent.kind` values.
AUDIO = "audio"  # `audio` holds 16-bit mono PCM at `output_sample_rate`.
OUTPUT_TRANSCRIPT = "output_transcript"  # `text`: what the model said.
INPUT_TRANSCRIPT = "input_transcript"  # `text`: what the model heard.
INTERRUPTED = "interrupted"  # The model stopped talking (barge-in).
TURN_COMPLETE = "turn_complete"  # The model finished a reply.
RESUMPTION_HANDLE = "resumption_handle"  # `text`: handle to resume with.
GO_AWAY = "go_away"  # The server will close the session soon; reconnect.
USAGE = "usage"  # `data`: token or runtime usage fields for cost accounting.


@dataclasses.dataclass(frozen=True)
class ServerEvent:
  """One thing the live API told us.

  Attributes:
    kind: One of the kinds above.
    audio: Model audio for AUDIO events.
    text: Transcript text or resumption handle.
    data: Optional structured metadata for events such as USAGE.
  """

  kind: str
  audio: bytes = b""
  text: str = ""
  data: Mapping[str, Any] | None = None


class LiveSession(abc.ABC):
  """An open connection to a live model.

  Methods (and `LiveClient.connect`) raise `ConnectionError`, `OSError`, or
  `TimeoutError` when the connection fails or drops; inference retries the tape
  on those and fails immediately on anything else. Clients translate library
  errors (e.g. `websockets.exceptions.ConnectionClosed`,
  `google.genai.errors.APIError`) accordingly.
  """

  @abc.abstractmethod
  async def send_audio(self, pcm: bytes, sample_rate: int) -> None:
    """Sends a chunk of user audio (16-bit mono PCM)."""

  @abc.abstractmethod
  async def send_frame(self, jpeg: bytes) -> None:
    """Sends one video frame (JPEG bytes)."""

  @abc.abstractmethod
  async def end_audio(self) -> None:
    """Tells the model the user audio stream has ended."""

  @abc.abstractmethod
  def receive(self) -> AsyncIterator[ServerEvent]:
    """Yields events until the session closes."""


class LiveClient(abc.ABC):
  """Opens sessions with one live model API.

  Attributes:
    name: Short client name recorded in `rollout.json`, e.g. "gemini_live".
    output_sample_rate: Sample rate of the model's audio.
    supports_video: Whether `send_frame` reaches the model.
    stream_tail_silence: Whether inference keeps streaming silent PCM chunks
      during `schemas.TAIL_S` after user audio ends (for continuous full-duplex
      APIs that advance only while input audio keeps arriving).
  """

  name: str = ""
  output_sample_rate: int = 24000
  supports_video: bool = True
  stream_tail_silence: bool = False

  @abc.abstractmethod
  def connect(
      self, resume_handle: str | None = None
  ) -> contextlib.AbstractAsyncContextManager[LiveSession]:
    """Opens a session, resuming a previous one if `resume_handle` is set.

    Raises `ConnectionError`, `OSError`, or `TimeoutError` on transient
    handshake or transport failures so inference can retry.
    """

  def describe(self) -> Mapping[str, Any]:
    """Returns the model and settings, recorded in `rollout.json`."""
    return {"client": self.name}
