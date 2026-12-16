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

"""Streams tapes to a live model and records rollouts (`liveav_bench infer`).

For each tape, `run_tape` opens one live session and, in real time, sends the
user audio in small chunks and the video as frames, while recording everything
the model sends back on the tape's clock (`recorder.Recorder`). The session
stays open for the whole tape so the model keeps its memory of earlier turns:

*   Planned server rotations (`GO_AWAY`) wait briefly for any active model turn
    to finish and then resume with the latest session handle.
*   Unplanned connection drops restart the whole tape from `t = 0` (up to
    `MAX_ATTEMPTS` tries with exponential backoff) so scored rollouts have no
    mid-tape gaps or lost turns.

After the tape ends, the session stays open for `schemas.TAIL_S` seconds so late
replies are recorded. Each rollout folder gets `output.wav`, `events.jsonl`, and
`rollout.json`, or `error.json` if the tape failed (FORMATS.md).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import datetime
import json
import math
import os
import re
import time
import traceback
from typing import Any

from liveav_bench import dataset
from liveav_bench import media as media_lib
from liveav_bench import recorder as recorder_lib
from liveav_bench import schemas
from liveav_bench import validation
from liveav_bench.clients import base

# Whole-tape attempts before giving up on transient transport drops.
MAX_ATTEMPTS = 5
# Initial backoff (seconds, scaled by `1 / speed`) doubled after each drop.
RETRY_BASE_DELAY_S = 1.0
# Maximum `GO_AWAY` session rotations allowed within a single attempt.
MAX_ROTATIONS = 3
# Tape-clock seconds to wait for an active turn to finish after `GO_AWAY`.
GO_AWAY_GRACE_S = 2.0
# Extra wall-clock seconds beyond `(duration_s + TAIL_S) / speed` before a hung
# attempt is cancelled.
WATCHDOG_GRACE_S = 30.0

_MANAGED_ROLLOUT_FILES = (
    schemas.OUTPUT_AUDIO_FILENAME,
    schemas.TRANSCRIPT_FILENAME,
    schemas.EVENTS_FILENAME,
    schemas.ROLLOUT_FILENAME,
    schemas.ERROR_FILENAME,
)

_SECRET_QUERY_RE = re.compile(
    r"([?&](?:key|api_key|token|auth_token)=)[^&\s'\"]+", re.IGNORECASE
)
_URL_USERINFO_RE = re.compile(r"([a-z][a-z0-9+.-]*://)[^/\s@'\"]+@")
_SECRET_ENV_VARS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "DASHSCOPE_API_KEY",
)


def redact_secrets(
    text: str, env_vars: Sequence[str] = _SECRET_ENV_VARS
) -> str:
  """Scrubs URL credentials, token query params, and configured API keys."""
  text = _SECRET_QUERY_RE.sub(r"\1[REDACTED]", text)
  text = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", text)
  for env_var in env_vars:
    secret = os.environ.get(env_var, "").strip()
    if len(secret) >= 4 and secret in text:
      text = text.replace(secret, "[REDACTED]")
  return text


@dataclasses.dataclass(frozen=True)
class TapeResult:
  """Outcome of streaming one tape.

  Attributes:
    tape_id: Identifier of the tape.
    status: Either `"completed"` or `"failed"`.
    sessions: Number of live sessions opened in the final attempt.
    error: Exception summary when `status == "failed"`, else `""`.
  """

  tape_id: str
  status: str
  sessions: int = 0
  error: str = ""


class _RotateSessionError(Exception):
  """The server sent `GO_AWAY` and a resumption handle is ready to rotate."""


class _Streamer:
  """Streams one attempt of a tape into a live client in real time."""

  def __init__(
      self,
      client: base.LiveClient,
      media: media_lib.Media,
      duration_s: float,
      recorder: recorder_lib.Recorder,
      speed: float,
      send_video: bool,
  ):
    self._client = client
    self._send_video = send_video
    self._media = media
    self._duration_s = duration_s
    self._recorder = recorder
    self._speed = speed
    self._next_chunk = 0
    self._next_frame = 0
    self._audio_ended = False
    self._handle: str | None = None
    self._rotations = 0
    self._rotate_started_s = 0.0
    self.sessions = 0
    self.reconnect_gaps_s: list[float] = []

  @property
  def _frames(self) -> Sequence[media_lib.Frame]:
    """Frames to stream (empty when video is disabled)."""
    return self._media.frames if self._send_video else ()

  @property
  def _media_sent(self) -> bool:
    """Whether all user audio (including `end_audio`) and frames were sent."""
    return self._audio_ended and self._next_frame >= len(self._frames)

  async def _sleep_until(self, t_s: float) -> None:
    delay = t_s - self._recorder.now()
    if delay > 0:
      await asyncio.sleep(delay / self._speed)

  async def _maybe_end_audio(self, session: base.LiveSession) -> None:
    if not self._audio_ended and self._next_chunk >= len(
        self._media.audio_chunks
    ):
      await session.end_audio()
      self._audio_ended = True
      self._recorder.log("audio_end")

  async def _send(self, session: base.LiveSession) -> None:
    """Sends audio chunks and frames, each at its time on the tape."""
    chunks = self._media.audio_chunks
    frames = self._frames
    if self._client.stream_tail_silence:
      total_samples = round(
          (self._duration_s + schemas.TAIL_S) * self._media.sample_rate
      )
      total_steps = (
          total_samples + self._media.chunk_samples - 1
      ) // self._media.chunk_samples
      limit_chunks = max(len(chunks), total_steps)
      silence_chunk = b"\x00" * (2 * self._media.chunk_samples)
    else:
      limit_chunks = len(chunks)
      silence_chunk = b""
    while self._next_chunk < limit_chunks or self._next_frame < len(frames):
      await self._maybe_end_audio(session)
      # Causal chunk-end pacing: dispatch chunk `k` spanning
      # `[k * chunk_s, (k + 1) * chunk_s)` only once its final sample exists
      # on the tape clock (no non-causal lookahead).
      chunk_ready_s = (self._next_chunk + 1) * self._media.chunk_s
      send_frame_next = self._next_chunk >= limit_chunks or (
          self._next_frame < len(frames)
          and frames[self._next_frame].t_s < chunk_ready_s - 1e-9
      )
      if send_frame_next:
        frame = frames[self._next_frame]
        await self._sleep_until(frame.t_s)
        await session.send_frame(frame.jpeg)
        self._next_frame += 1
      else:
        await self._sleep_until(chunk_ready_s)
        pcm = (
            chunks[self._next_chunk]
            if self._next_chunk < len(chunks)
            else silence_chunk
        )
        await session.send_audio(pcm, self._media.sample_rate)
        self._next_chunk += 1
    await self._maybe_end_audio(session)
    await self._sleep_until(self._duration_s + schemas.TAIL_S)

  async def _receive(self, session: base.LiveSession) -> None:
    """Records server events until the session closes or rotates on `GO_AWAY`."""
    turn_open = False
    rotating = False
    rotate_deadline = 0.0
    events = session.receive().__aiter__()
    while True:
      if rotating:
        try:
          event = await asyncio.wait_for(
              events.__anext__(), timeout=rotate_deadline - time.monotonic()
          )
        except (
            StopAsyncIteration,
            ConnectionError,
            OSError,
            asyncio.TimeoutError,
        ):
          break
      else:
        try:
          event = await events.__anext__()
        except StopAsyncIteration:
          raise ConnectionError("Session closed early.") from None

      if event.kind == base.GO_AWAY:
        self._recorder.log(base.GO_AWAY)
        if not turn_open:
          break
        if not rotating:
          rotating = True
          rotate_deadline = time.monotonic() + GO_AWAY_GRACE_S / self._speed
      elif event.kind == base.AUDIO:
        turn_open = True
        self._recorder.add_audio(event.audio)
      elif event.kind == base.INTERRUPTED:
        turn_open = False
        self._recorder.interrupt()
        if rotating and self._handle is not None:
          break
      elif event.kind == base.OUTPUT_TRANSCRIPT:
        turn_open = True
        self._recorder.log(event.kind, text=event.text)
      elif event.kind == base.INPUT_TRANSCRIPT:
        self._recorder.log(event.kind, text=event.text)
      elif event.kind == base.RESUMPTION_HANDLE:
        # Empty means "not resumable at this moment" (e.g. mid-reply), not
        # "forget the session": keep the last good handle.
        if event.text:
          self._handle = event.text
          if rotating and not turn_open:
            break
      elif event.kind == base.USAGE:
        if event.data:
          fields = {
              k: v
              for k, v in event.data.items()
              if k not in ("t_sec", "type") and v is not None
          }
          if fields:
            self._recorder.log(base.USAGE, **fields)
      else:
        if event.kind == base.TURN_COMPLETE:
          turn_open = False
        self._recorder.log(event.kind)
        if rotating and not turn_open and self._handle is not None:
          break

    if self._handle is None:
      raise ConnectionError("Server sent go_away without a resumption handle.")
    self._rotate_started_s = self._recorder.now()
    raise _RotateSessionError()

  async def _run_session(self) -> None:
    """Streams in one session until the tape ends or the session rotates."""
    async with self._client.connect(self._handle) as session:
      if not self.sessions:
        # The tape starts once the first session is open, so a slow first
        # handshake doesn't turn into a burst of backlogged audio.
        self._recorder.start()
      else:
        self.reconnect_gaps_s.append(
            round(self._recorder.now() - self._rotate_started_s, 4)
        )
      self.sessions += 1
      self._recorder.log("session_start", resumed=self._handle is not None)
      send = asyncio.create_task(self._send(session))
      receive = asyncio.create_task(self._receive(session))
      try:
        done, _ = await asyncio.wait(
            {send, receive}, return_when=asyncio.FIRST_COMPLETED
        )
      finally:
        for task in (send, receive):
          if not task.done():
            task.cancel()
        await asyncio.gather(send, receive, return_exceptions=True)
      # A send error takes precedence over the receiver's reconnect request.
      for task in (send, receive):
        if task in done:
          task.result()

  def _finish_at_deadline(self, cause: BaseException) -> None:
    if self._media_sent:
      return
    raise ConnectionError(
        "Session closed before user media finished streaming."
    ) from cause

  async def run(self) -> None:
    """Streams one clean attempt of the tape, rotating only on `GO_AWAY`."""
    while True:
      try:
        await self._run_session()
        return
      except _RotateSessionError as e:
        if self._recorder.now() >= self._duration_s + schemas.TAIL_S:
          self._finish_at_deadline(e)
          return
        self._rotations += 1
        if self._rotations > MAX_ROTATIONS:
          raise ConnectionError(
              "Session rotated too many times on go_away."
          ) from e
      except (ConnectionError, OSError, asyncio.TimeoutError) as e:
        if self._recorder.now() >= self._duration_s + schemas.TAIL_S:
          self._finish_at_deadline(e)
          return
        self._recorder.log("connection_error", error=redact_secrets(str(e)))
        raise


def _clear_rollout_dir(rollout_dir: str) -> None:
  for name in _MANAGED_ROLLOUT_FILES:
    path = os.path.join(rollout_dir, name)
    if os.path.lexists(path):
      os.remove(path)
  os.makedirs(rollout_dir, exist_ok=True)


def _write_events(
    rollout_dir: str, events: Sequence[Mapping[str, Any]]
) -> None:
  with open(
      os.path.join(rollout_dir, schemas.EVENTS_FILENAME),
      "wt",
      encoding="utf-8",
  ) as f:
    for event in events:
      f.write(json.dumps(event, ensure_ascii=False) + "\n")


def _write_error(rollout_dir: str, tape_id: str, error: BaseException) -> None:
  dataset.write_json_atomic(
      os.path.join(rollout_dir, schemas.ERROR_FILENAME),
      {
          "format_version": schemas.FORMAT_VERSION,
          "tape_id": tape_id,
          "error": redact_secrets(f"{type(error).__name__}: {error}"),
          "traceback": [
              redact_secrets(line) for line in traceback.format_exception(error)
          ],
      },
  )


def _write_completed_rollout(
    rollout_dir: str,
    tape: schemas.Tape,
    started: datetime.datetime,
    client: base.LiveClient,
    send_video: bool,
    media: media_lib.Media,
    recorder: recorder_lib.Recorder,
    attempts: int,
    streamer: _Streamer,
) -> None:
  """Writes `output.wav`, `events.jsonl`, and `rollout.json` on disk."""
  client_info = dict(client.describe())
  recorder.write(rollout_dir, tape.duration_s)
  dataset.write_json_atomic(
      os.path.join(rollout_dir, schemas.ROLLOUT_FILENAME),
      {
          "format_version": schemas.FORMAT_VERSION,
          "tape_id": tape.tape_id,
          "status": "completed",
          "started_at": started.isoformat(timespec="seconds"),
          "client": client_info,
          "video": send_video,
          "audio_sample_rate": media.sample_rate,
          "audio_chunk_samples": media.chunk_samples,
          "n_frames": len(media.frames) if send_video else 0,
          "attempts": attempts,
          "sessions": streamer.sessions,
          "reconnect_gaps_s": list(streamer.reconnect_gaps_s),
      },
  )


def _write_failed_rollout(
    rollout_dir: str,
    tape_id: str,
    events: Sequence[Mapping[str, Any]],
    error: BaseException,
) -> None:
  output_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
  if os.path.lexists(output_path):
    os.remove(output_path)
  if events:
    _write_events(rollout_dir, events)
  _write_error(rollout_dir, tape_id, error)


async def run_tape(
    tape: schemas.Tape,
    client: base.LiveClient,
    rollout_dir: str,
    *,
    media: media_lib.Media | None = None,
    video: bool = True,
    speed: float = 1.0,
) -> TapeResult:
  """Streams `tape` to `client` and writes its rollout folder.

  Args:
    tape: Tape metadata and input paths.
    client: Live-model client to stream into.
    rollout_dir: Destination `<rollouts_dir>/<tape_id>` directory.
    media: Pre-decoded media; if None, decoded from `tape` on a worker thread.
    video: Whether to stream video frames when `client.supports_video` is True.
    speed: Playback time multiplier (must be positive; 1.0 is real time).

  Returns:
    `TapeResult` with status `"completed"` or `"failed"`.

  Raises:
    ValueError: If `speed` is not positive.
  """
  if not math.isfinite(speed) or speed <= 0:
    raise ValueError(f"speed must be positive, got {speed}.")
  started = datetime.datetime.now(datetime.timezone.utc)
  recorder: recorder_lib.Recorder | None = None
  streamer: _Streamer | None = None
  try:
    await asyncio.to_thread(_clear_rollout_dir, rollout_dir)
    send_video = video and client.supports_video
    if media is None:
      media = await asyncio.to_thread(
          media_lib.load_media,
          tape.audio_path,
          tape.video_path if send_video else None,
      )
    attempt = 1
    while True:
      recorder = recorder_lib.Recorder(
          client.output_sample_rate, clock=lambda: time.monotonic() * speed
      )
      streamer = _Streamer(
          client, media, tape.duration_s, recorder, speed, send_video
      )
      try:
        await asyncio.wait_for(
            streamer.run(),
            timeout=(tape.duration_s + schemas.TAIL_S) / speed
            + WATCHDOG_GRACE_S,
        )
        break
      except (ConnectionError, OSError, asyncio.TimeoutError):
        if attempt >= MAX_ATTEMPTS:
          raise
        delay_s = RETRY_BASE_DELAY_S * (2 ** (attempt - 1)) / speed
        await asyncio.sleep(delay_s)
        attempt += 1
    await asyncio.to_thread(
        _write_completed_rollout,
        rollout_dir,
        tape,
        started,
        client,
        send_video,
        media,
        recorder,
        attempt,
        streamer,
    )
    return TapeResult(tape.tape_id, "completed", sessions=streamer.sessions)
  except Exception as e:  # pylint: disable=broad-exception-caught
    await asyncio.to_thread(
        _write_failed_rollout,
        rollout_dir,
        tape.tape_id,
        recorder.events if recorder is not None else (),
        e,
    )
    return TapeResult(
        tape.tape_id,
        "failed",
        sessions=streamer.sessions if streamer is not None else 0,
        error=redact_secrets(f"{type(e).__name__}: {e}"),
    )


def _completed_result(
    rollout_dir: str,
    tape_id: str,
    expected_client: Mapping[str, Any],
    expected_video: bool,
) -> TapeResult | None:
  """Returns the existing completed `TapeResult` if it matches this run."""
  rollout_path = os.path.join(rollout_dir, schemas.ROLLOUT_FILENAME)
  error_path = os.path.join(rollout_dir, schemas.ERROR_FILENAME)
  if (
      not os.path.isfile(rollout_path)
      or os.path.lexists(error_path)
      or validation.rollout_dir_errors(rollout_dir)
  ):
    return None
  data = dataset.read_json(rollout_path)
  if (
      data.get("status") != "completed"
      or data.get("tape_id") != tape_id
      or data.get("client") != expected_client
      or data.get("video") != expected_video
  ):
    return None
  sessions = data.get("sessions", 0)
  n_sessions = (
      sessions
      if isinstance(sessions, int) and not isinstance(sessions, bool)
      else 0
  )
  return TapeResult(tape_id, "completed", sessions=n_sessions)


async def run_inference(
    tapes: Sequence[schemas.Tape],
    rollouts_dir: str,
    client_factory: Callable[[], base.LiveClient],
    *,
    num_workers: int = 1,
    skip_existing: bool = False,
    video: bool = True,
    speed: float = 1.0,
    on_done: Callable[[TapeResult], Any] | None = None,
) -> list[TapeResult]:
  """Streams `tapes` into `rollouts_dir` and writes `results.json`.

  Args:
    tapes: Tapes to stream (must have unique `tape_id`s).
    rollouts_dir: Parent directory receiving `<tape_id>/` rollout folders and
      `results.json`.
    client_factory: Builds a fresh `LiveClient` per streamed tape.
    num_workers: Maximum number of tapes streamed concurrently (at least 1).
    skip_existing: If True, keep valid completed rollout folders whose `client`
      and `video` settings match the current run.
    video: Whether to stream video frames when the client supports video.
    speed: Playback time multiplier forwarded to `run_tape` (must be positive).
    on_done: Optional callback invoked with each `TapeResult` as it finishes.

  Returns:
    `TapeResult`s in the same order as `tapes`.

  Raises:
    ValueError: If `num_workers < 1`, `speed <= 0`, or `tapes` contains
      duplicate `tape_id`s.
  """
  if num_workers < 1:
    raise ValueError(f"num_workers must be at least 1, got {num_workers}.")
  if not math.isfinite(speed) or speed <= 0:
    raise ValueError(f"speed must be positive, got {speed}.")
  tape_ids = [t.tape_id for t in tapes]
  if len(set(tape_ids)) != len(tape_ids):
    raise ValueError("tapes must have unique tape ids.")
  semaphore = asyncio.Semaphore(num_workers)
  spare_client: base.LiveClient | None = None
  expected_config: tuple[dict[str, Any], bool] | None = None

  def run_config() -> tuple[dict[str, Any], bool]:
    nonlocal spare_client, expected_config
    if expected_config is None:
      spare_client = client_factory()
      expected_config = (
          dict(spare_client.describe()),
          video and spare_client.supports_video,
      )
    return expected_config

  def next_client() -> base.LiveClient:
    nonlocal spare_client
    if spare_client is not None:
      client, spare_client = spare_client, None
      return client
    return client_factory()

  async def one(tape: schemas.Tape) -> TapeResult:
    rollout_dir = os.path.join(rollouts_dir, tape.tape_id)
    if skip_existing:
      expected_client, expected_video = run_config()
      existing = await asyncio.to_thread(
          _completed_result,
          rollout_dir,
          tape.tape_id,
          expected_client,
          expected_video,
      )
    else:
      existing = None
    if existing is not None:
      result = existing
    else:
      async with semaphore:
        result = await run_tape(
            tape, next_client(), rollout_dir, video=video, speed=speed
        )
    if on_done is not None:
      on_done(result)
    return result

  results = await asyncio.gather(*(one(t) for t in tapes))
  await asyncio.to_thread(
      dataset.write_json_atomic,
      os.path.join(rollouts_dir, schemas.RESULTS_FILENAME),
      {
          "format_version": schemas.FORMAT_VERSION,
          "tapes": [dataclasses.asdict(r) for r in results],
      },
  )
  return list(results)
