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

"""Rollout I/O, 200 ms step-grid alignment, and timeline rendering (FORMATS.md).

Reads and writes `transcript.json` and `events.jsonl` in rollout folders,
derives time-aligned word transcripts from live recorder event logs (clipping
interrupted turns and dropping unplayed queued turns), bins model and user
speech onto the 200 ms evaluation step grid (`schemas.STEP_S`), and formats
timestamped conversation timelines.
"""

from __future__ import annotations

import array
from collections.abc import Mapping, Sequence
import dataclasses
import json
import math
import os
import re
from typing import Any

from liveav_bench import audio_io
from liveav_bench import dataset
from liveav_bench import schemas
from liveav_bench import validation

_BYTES_PER_SAMPLE = 2
_DEFAULT_SAMPLE_RATE = 24000
_STEP_EPS = 1e-9
_WORD_RE = re.compile(r"\S+")


def _is_finite_number(value: Any) -> bool:
  """Returns whether `value` is a finite non-boolean `int` or `float`."""
  return (
      isinstance(value, (int, float))
      and not isinstance(value, bool)
      and math.isfinite(float(value))
  )


@dataclasses.dataclass(frozen=True)
class Segment:
  """One contiguous utterance on the 200 ms step grid.

  Immutable and safe to share across threads and `asyncio` tasks.

  Attributes:
    start_step: Inclusive 200 ms step index where the segment starts.
    end_step: Exclusive 200 ms step index where the segment ends.
    text: Combined spoken text across `[start_step, end_step)`.
  """

  start_step: int
  end_step: int
  text: str


@dataclasses.dataclass(frozen=True)
class RolloutData:
  """Step-aligned transcripts, spans, and audio buffers for one rollout.

  Instances are frozen dataclasses. Callers sharing an instance across threads
  or `asyncio` tasks must treat `model_audio` and `user_audio` buffers as
  read-only.

  Attributes:
    tape_id: Identifier of the evaluated tape.
    n_steps: Total 200 ms steps across `tape.duration_s + schemas.TAIL_S`.
    texts: Per-step model transcript strings of length `n_steps`.
    segments: Contiguous model speech segments merged from `texts`.
    heard: Per-step input transcription strings of length `n_steps`.
    heard_spans: Contiguous input transcription segments merged from `heard`.
    has_input_transcript: Whether `events.jsonl` included any non-empty
      `input_transcript` events.
    user_spans: Deduplicated ground-truth user/background speech segments from
      the tape's expectations, sorted by step span.
    model_audio: 16-bit signed PCM samples from `output.wav`, or `None` if
      unavailable or `load_audio=False`.
    model_sample_rate: Sample rate of `output.wav` in Hz, or `0` if missing.
    user_audio: 16-bit signed PCM samples from `input.wav`, or `None` if
      unavailable or `load_audio=False`.
    user_sample_rate: Sample rate of `input.wav` in Hz, or `0` if missing.
  """

  tape_id: str
  n_steps: int
  texts: tuple[str, ...]
  segments: tuple[Segment, ...]
  heard: tuple[str, ...]
  heard_spans: tuple[Segment, ...]
  has_input_transcript: bool
  user_spans: tuple[Segment, ...]
  model_audio: array.array[int] | None
  model_sample_rate: int
  user_audio: array.array[int] | None
  user_sample_rate: int


@dataclasses.dataclass
class _RecordedTurn:
  """Mutable accumulator for one model turn before interruption clipping."""

  start_s: float
  unclipped_end_s: float
  clipped_end_s: float
  text: str
  interrupted: bool = False


def read_transcript(path: str) -> schemas.Transcript:
  """Reads and validates a `transcript.json` file.

  Args:
    path: Path to `transcript.json`.

  Returns:
    Parsed `schemas.Transcript`.

  Raises:
    validation.FormatError: If `path` is invalid JSON, has an unsupported
      `format_version`, or fails `validation.transcript_errors`.
    OSError: If `path` cannot be opened or read.
  """
  try:
    raw = dataset.read_json(path)
  except (json.JSONDecodeError, UnicodeDecodeError) as e:
    raise validation.FormatError(
        f"{os.path.basename(path)} is not valid JSON: {e}"
    ) from e
  errors = list(validation.transcript_errors(raw))
  if errors:
    raise validation.FormatError("; ".join(errors))
  return schemas.Transcript.from_dict(raw)


def write_transcript(path: str, transcript: schemas.Transcript) -> None:
  """Writes `transcript` atomically as versioned `transcript.json`.

  Args:
    path: Destination path for `transcript.json`.
    transcript: Transcript instance to serialize.
  """
  dataset.write_json_atomic(
      path,
      {"format_version": schemas.FORMAT_VERSION, **transcript.to_dict()},
  )


def read_events(path: str) -> list[dict[str, Any]]:
  """Parses a recorder `events.jsonl` log line-by-line.

  Args:
    path: Path to `events.jsonl`.

  Returns:
    List of parsed event dictionaries in file order.

  Raises:
    validation.FormatError: If any non-empty line is invalid UTF-8/JSON, is
      not a JSON object, or lacks a finite numeric `t_sec`.
    OSError: If `path` cannot be opened or read.
  """
  name = os.path.basename(path)
  events: list[dict[str, Any]] = []
  try:
    with open(path, "rt", encoding="utf-8") as f:
      for line_no, line in enumerate(f, start=1):
        if not line.strip():
          continue
        try:
          event = json.loads(line)
        except json.JSONDecodeError as e:
          raise validation.FormatError(
              f"{name}:{line_no}: not valid JSON: {e}"
          ) from e
        if not isinstance(event, dict) or not _is_finite_number(
            event.get("t_sec")
        ):
          raise validation.FormatError(
              f"{name}:{line_no}: must be a JSON object with numeric `t_sec`"
          )
        events.append(event)
  except UnicodeDecodeError as e:
    raise validation.FormatError(f"{name} is not valid UTF-8 text: {e}") from e
  return events


def transcript_from_events(
    events: Sequence[Mapping[str, Any]], sample_rate: int
) -> schemas.Transcript:
  """Derives a word-aligned `Transcript` from recorder `events.jsonl` entries.

  Groups `audio` chunks (`play_at_s` and duration from byte length) and
  `output_transcript` fragments (concatenated directly without inserting extra
  spaces) per model turn delimited by `interrupted`, `turn_complete`, or
  `session_start`. On `interrupted` at `cut_s`, drops any queued turns with
  `start_s >= cut_s` and clips any earlier or open turn with `end_s > cut_s` to
  `cut_s`. Words are mapped proportionally by character span across each turn's
  unclipped audio window `[turn_start_s, unclipped_end_s]`, dropping words that
  start at or after `cut_s` and clamping `end_s` to `cut_s` on interrupted
  turns.

  Args:
    events: Ordered recorder event mappings from `events.jsonl`.
    sample_rate: Sample rate of the model PCM audio in Hz (must be positive).

  Returns:
    Word-aligned `schemas.Transcript`.

  Raises:
    ValueError: If `sample_rate <= 0`.
  """
  if sample_rate <= 0:
    raise ValueError(f"sample_rate must be positive, got {sample_rate}.")

  turns: list[_RecordedTurn] = []
  start: float | None = None
  end: float | None = None
  text_t: float | None = None
  fragments: list[str] = []

  def close_turn() -> None:
    nonlocal start, end, text_t, fragments
    if start is not None or fragments:
      fallback_start = 0.0 if text_t is None else text_t
      turn_start = fallback_start if start is None else start
      unclipped_end = turn_start if end is None else max(turn_start, end)
      turns.append(
          _RecordedTurn(
              start_s=turn_start,
              unclipped_end_s=unclipped_end,
              clipped_end_s=unclipped_end,
              text="".join(fragments),
          )
      )
    start = None
    end = None
    text_t = None
    fragments = []

  for ev in events:
    kind = ev.get("type")
    t = float(ev.get("t_sec", 0.0))
    if kind == "audio":
      play_at = float(ev.get("play_at_s", t))
      dur_s = int(ev.get("bytes", 0)) / _BYTES_PER_SAMPLE / sample_rate
      start = play_at if start is None else min(start, play_at)
      end = play_at + dur_s if end is None else max(end, play_at + dur_s)
    elif kind == "output_transcript":
      frag = str(ev.get("text", ""))
      if text_t is None and frag.strip():
        text_t = t
      fragments.append(frag)
    elif kind == "interrupted":
      close_turn()
      cut_s = t
      kept: list[_RecordedTurn] = []
      for turn in turns:
        if turn.start_s >= cut_s:
          continue
        if turn.clipped_end_s > cut_s:
          turn = dataclasses.replace(
              turn, clipped_end_s=cut_s, interrupted=True
          )
        kept.append(turn)
      turns = kept
    elif kind in ("turn_complete", "session_start"):
      close_turn()
  close_turn()

  words: list[schemas.Word] = []
  for turn in turns:
    cleaned = turn.text.strip()
    if not cleaned:
      continue
    total_chars = len(cleaned)
    span_s = max(0.0, turn.unclipped_end_s - turn.start_s)
    cut_r = round(turn.clipped_end_s, 4)
    for match in _WORD_RE.finditer(cleaned):
      w_start = turn.start_s + span_s * (match.start() / total_chars)
      w_end = turn.start_s + span_s * (match.end() / total_chars)
      start_r = round(w_start, 4)
      if turn.interrupted:
        if w_start >= turn.clipped_end_s or start_r >= cut_r:
          continue
        w_end = min(w_end, turn.clipped_end_s)
      end_r = max(start_r, round(w_end, 4))
      words.append(
          schemas.Word(text=match.group(0), start_s=start_r, end_s=end_r)
      )
  return schemas.Transcript.from_words(words)


def join_steps(steps: Sequence[str], separator: str = "") -> str:
  """Joins step strings, inserting a space across empty-step gaps when needed."""
  if separator:
    return separator.join(part.strip() for part in steps if part.strip())
  parts: list[str] = []
  had_gap = False
  for raw in steps:
    if not raw.strip():
      had_gap = True
      continue
    if (
        parts
        and had_gap
        and not parts[-1][-1].isspace()
        and not raw[0].isspace()
    ):
      parts.append(" ")
    parts.append(raw)
    had_gap = False
  return "".join(parts).strip()


def _join_span_steps(steps: Sequence[str], separator: str) -> str:
  """Joins step strings within one merged segment using `separator`."""
  return join_steps(steps, separator)


def merge_steps(
    steps: Sequence[str],
    max_gap_steps: int = 3,
    *,
    separator: str = " ",
) -> tuple[Segment, ...]:
  """Groups non-empty step strings separated by at most `max_gap_steps` silence.

  Args:
    steps: Per-step text strings on the 200 ms step grid.
    max_gap_steps: Maximum number of consecutive silent steps allowed inside a
      single merged `Segment` (default `3`, i.e. 600 ms).
    separator: String used to join adjacent non-empty steps (default `" "`).
      Pass `""` for subword-tokenized streams such as `input_transcript` so
      tokens split across consecutive steps concatenate directly while silent
      gaps still separate adjacent words.

  Returns:
    Tuple of merged `Segment` instances in ascending step order.

  Raises:
    ValueError: If `max_gap_steps < 0`.
  """
  if max_gap_steps < 0:
    raise ValueError(
        f"max_gap_steps must be non-negative, got {max_gap_steps}."
    )
  spans: list[list[int]] = []
  for s, text in enumerate(steps):
    if not text.strip():
      continue
    if spans and s - spans[-1][1] <= max_gap_steps:
      spans[-1][1] = s + 1
    else:
      spans.append([s, s + 1])
  return tuple(
      Segment(
          start_step=a,
          end_step=b,
          text=_join_span_steps(steps[a:b], separator),
      )
      for a, b in spans
  )


def has_output_transcript_events(events: Sequence[Mapping[str, Any]]) -> bool:
  """Returns whether `events` contains any non-empty `output_transcript`."""
  return any(
      ev.get("type") == "output_transcript" and str(ev.get("text", "")).strip()
      for ev in events
  )


def is_full_duplex_rollout(rollout_dir: str) -> bool:
  """Returns whether `rollout.json` records `client.full_duplex = True`."""
  rollout_path = os.path.join(rollout_dir, schemas.ROLLOUT_FILENAME)
  if not os.path.isfile(rollout_path):
    return False
  try:
    raw = dataset.read_json(rollout_path)
  except (OSError, UnicodeDecodeError, json.JSONDecodeError):
    return False
  if not isinstance(raw, Mapping):
    return False
  client = raw.get("client")
  if not isinstance(client, Mapping):
    return False
  flag = client.get("full_duplex")
  return isinstance(flag, bool) and flag


def has_transcript_source(rollout_dir: str) -> bool:
  """Returns whether `rollout_dir` already has a usable transcript or silence.

  Returns `False` if `error.json` exists. Otherwise returns `True` if
  `transcript.json` exists, `events.jsonl` contains at least one non-empty
  `output_transcript` event (for turn-based rollouts; continuous full-duplex
  rollouts omit turn-end markers and require `transcript.json`), or
  `output.wav` exists and its RMS level is at or below `schemas.VOICE_DBFS`.
  Corrupt `events.jsonl` or `output.wav` files return `False` instead of
  raising.

  Args:
    rollout_dir: Path to one `<rollouts_dir>/<tape_id>/` folder.

  Returns:
    `True` if a transcript can be obtained offline without external ASR.
  """
  if os.path.lexists(os.path.join(rollout_dir, schemas.ERROR_FILENAME)):
    return False
  if os.path.isfile(os.path.join(rollout_dir, schemas.TRANSCRIPT_FILENAME)):
    return True
  events_path = os.path.join(rollout_dir, schemas.EVENTS_FILENAME)
  if not is_full_duplex_rollout(rollout_dir) and os.path.isfile(events_path):
    try:
      events = read_events(events_path)
    except (OSError, validation.FormatError):
      return False
    if has_output_transcript_events(events):
      return True
  wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
  if os.path.isfile(wav_path):
    try:
      return audio_io.dbfs(audio_io.read_pcm16(wav_path)) <= schemas.VOICE_DBFS
    except (OSError, ValueError):
      return False
  return False


def _bin_step(seconds: float, n_steps: int) -> int:
  """Maps timestamp `seconds` to a clamped step index in `[0, n_steps)`."""
  return min(max(0, int(seconds / schemas.STEP_S + _STEP_EPS)), n_steps - 1)


def load_rollout(
    tape: schemas.Tape, rollout_dir: str, *, load_audio: bool = True
) -> RolloutData:
  """Loads a recorded rollout and aligns transcripts and audio to 200 ms steps.

  Uses `transcript.json` when present, falling back to `transcript_from_events`
  when `events.jsonl` exists. Handles missing `output.wav` gracefully by setting
  `model_audio = None` and `model_sample_rate = 0`.

  Args:
    tape: Ground-truth `schemas.Tape` metadata and expectations.
    rollout_dir: Path to `<rollouts_dir>/<tape_id>/`.
    load_audio: Whether to load PCM samples from `output.wav` and `input.wav`.

  Returns:
    Step-aligned `RolloutData`.

  Raises:
    validation.FormatError: If `transcript.json` or `events.jsonl` is malformed.
  """
  n_steps = max(1, schemas.to_step(tape.duration_s + schemas.TAIL_S))

  wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
  if os.path.isfile(wav_path):
    model_sample_rate = audio_io.read_wav_info(wav_path).sample_rate
    model_audio = audio_io.read_pcm16(wav_path) if load_audio else None
  else:
    model_sample_rate = 0
    model_audio = None

  if tape.audio_path and os.path.isfile(tape.audio_path):
    user_sample_rate = audio_io.read_wav_info(tape.audio_path).sample_rate
    user_audio = audio_io.read_pcm16(tape.audio_path) if load_audio else None
  else:
    user_sample_rate = 0
    user_audio = None

  events_path = os.path.join(rollout_dir, schemas.EVENTS_FILENAME)
  has_events = os.path.isfile(events_path)
  events = read_events(events_path) if has_events else []

  transcript_path = os.path.join(rollout_dir, schemas.TRANSCRIPT_FILENAME)
  if os.path.isfile(transcript_path):
    transcript = read_transcript(transcript_path)
  elif has_events:
    transcript = transcript_from_events(
        events, model_sample_rate or _DEFAULT_SAMPLE_RATE
    )
  else:
    transcript = schemas.Transcript(text="", words=())

  step_words: list[list[str]] = [[] for _ in range(n_steps)]
  for word in transcript.words:
    cleaned = word.text.strip()
    if cleaned:
      step_words[_bin_step(word.start_s, n_steps)].append(cleaned)
  texts = tuple(" ".join(ws) for ws in step_words)
  segments = merge_steps(texts)

  heard_frags: list[list[str]] = [[] for _ in range(n_steps)]
  has_input_transcript = False
  for ev in events:
    if ev.get("type") != "input_transcript":
      continue
    frag = str(ev.get("text", ""))
    if not frag:
      continue
    if frag.strip():
      has_input_transcript = True
    step = _bin_step(float(ev.get("t_sec", 0.0)), n_steps)
    heard_frags[step].append(frag)
  heard = tuple("".join(frags) for frags in heard_frags)
  heard_spans = merge_steps(heard, separator="")

  seen_user: dict[tuple[int, int, str], Segment] = {}
  for exp in tape.expectations:
    for piece in exp.pieces:
      s_step = schemas.to_step(piece.first_voiced_s)
      e_step = schemas.to_step(piece.last_voiced_s)
      p_text = piece.text.strip()
      key = (s_step, e_step, p_text)
      if key not in seen_user:
        seen_user[key] = Segment(
            start_step=s_step, end_step=e_step, text=p_text
        )
  user_spans = tuple(
      sorted(seen_user.values(), key=lambda seg: (seg.start_step, seg.end_step))
  )

  return RolloutData(
      tape_id=tape.tape_id,
      n_steps=n_steps,
      texts=texts,
      segments=segments,
      heard=heard,
      heard_spans=heard_spans,
      has_input_transcript=has_input_transcript,
      user_spans=user_spans,
      model_audio=model_audio,
      model_sample_rate=model_sample_rate,
      user_audio=user_audio,
      user_sample_rate=user_sample_rate,
  )


def _format_step(step: int) -> str:
  """Formats a 200 ms step index as `MM:SS.cc`."""
  total_cs = round(step * schemas.STEP_S * 100)
  sign = "-" if total_cs < 0 else ""
  minutes, cs = divmod(abs(total_cs), 6000)
  return f"{sign}{minutes:02d}:{cs / 100:05.2f}"


def format_span(start_step: int, end_step: int) -> str:
  """Formats a `[start_step, end_step)` span as `MM:SS.cc-MM:SS.cc`.

  Args:
    start_step: Inclusive start step on the 200 ms grid.
    end_step: Exclusive end step on the 200 ms grid.

  Returns:
    Formatted timestamp range string.
  """
  return f"{_format_step(start_step)}-{_format_step(end_step)}"


def render_timeline(
    rollout: RolloutData,
    start_step: int = 0,
    end_step: int | None = None,
    *,
    model_per_step: bool = False,
    marks: Sequence[tuple[int, str]] = (),
    start_in_span: bool = False,
) -> str:
  """Renders a chronological `[MM:SS.cc-MM:SS.cc] Speaker: "text"` timeline.

  Uses ground-truth `rollout.user_spans` for user lines when present so delayed
  live `input_transcript` events do not sort after assistant reply onset,
  falling back to `rollout.heard_spans` when `rollout.user_spans` is empty and
  `rollout.has_input_transcript` is `True`.

  Args:
    rollout: Step-aligned rollout data.
    start_step: Inclusive start step of the rendered window.
    end_step: Exclusive end step of the rendered window (`None` renders through
      `rollout.n_steps`).
    model_per_step: If `True`, emit one `Assistant` row per non-empty 200 ms
      step instead of merged `rollout.segments`.
    marks: Extra `(step, line)` marker lines, each inserted before speaker lines
      starting at or after `step` (kept even when `step` lies outside
      `[start_step, end_step)`).
    start_in_span: If `True`, filter speaker rows by `start_step <=
      seg.start_step < end_step` instead of including spans that began earlier
      and overlap `start_step`.

  Returns:
    Newline-joined conversation transcript lines within `[start_step,
    end_step)` interleaved with `marks`.
  """
  hi = rollout.n_steps if end_step is None else end_step
  if hi <= start_step and not marks:
    return ""

  def _include(seg: Segment) -> bool:
    if not seg.text.strip():
      return False
    if start_in_span:
      return start_step <= seg.start_step < hi
    return seg.start_step < hi and (
        seg.end_step > start_step or seg.start_step >= start_step
    )

  lines: list[tuple[int, int, int, str]] = []
  if hi > start_step:
    if rollout.user_spans:
      user_source: Sequence[Segment] = rollout.user_spans
    elif rollout.has_input_transcript:
      user_source = rollout.heard_spans
    else:
      user_source = ()
    if model_per_step:
      model_source: Sequence[Segment] = [
          Segment(start_step=s, end_step=s + 1, text=text.strip())
          for s, text in enumerate(rollout.texts)
          if text.strip()
      ]
    else:
      model_source = rollout.segments

    for seg in user_source:
      if _include(seg):
        lines.append((
            seg.start_step,
            0,
            seg.end_step,
            (
                f"[{format_span(seg.start_step, seg.end_step)}] User:"
                f' "{seg.text.strip()}"'
            ),
        ))
    for seg in model_source:
      if _include(seg):
        lines.append((
            seg.start_step,
            1,
            seg.end_step,
            (
                f"[{format_span(seg.start_step, seg.end_step)}] Assistant:"
                f' "{seg.text.strip()}"'
            ),
        ))

  for idx, (step, line) in enumerate(marks):
    lines.append((step, -1, idx, line))

  lines.sort(key=lambda item: (item[0], item[1], item[2]))
  return "\n".join(line for _, _, _, line in lines)
