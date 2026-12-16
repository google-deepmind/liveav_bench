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

"""Data schemas for LiveAV-Bench tapes, expectations, and transcripts (FORMATS.md).

A tape is one folder holding a video (`input.mp4`), the user audio streamed
alongside it (`input.wav`), and `expectations.json` listing the expectations to
score. Each expectation is one moment of the tape with one expected behavior,
for example a barge-in about something shown, a backchannel the model should
talk through, or a visual event it should call out.

All times are seconds from the start of the tape. Code-timed metrics use a
200 ms step grid (`STEP_S`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import math
import os
from typing import Any

# Version of the on-disk tape, rollout, and rating formats (FORMATS.md).
FORMAT_VERSION = 1

# Step grid of code-timed metrics, and the silent tail recorded after a tape
# ends so late replies are still heard (40 steps of 200 ms).
STEP_S = 0.2
TAIL_S = 8.0
# User audio quieter than this (RMS, dBFS) counts as silence.
VOICE_DBFS = -60.0

# Tape folder: `<tapes_dir>/<tape_id>/`.
EXPECTATIONS_FILENAME = "expectations.json"
VIDEO_FILENAME = "input.mp4"
AUDIO_FILENAME = "input.wav"
MANIFEST_FILENAME = "manifest.json"

# Rollout files (`<rollouts_dir>/<tape_id>/`) and `results.json`.
OUTPUT_AUDIO_FILENAME = "output.wav"
TRANSCRIPT_FILENAME = "transcript.json"
EVENTS_FILENAME = "events.jsonl"
ROLLOUT_FILENAME = "rollout.json"
ERROR_FILENAME = "error.json"
RESULTS_FILENAME = "results.json"

# Rating outputs (`<ratings_dir>/`).
SUMMARY_FILENAME = "summary.json"
RATINGS_DIRNAME = "ratings"
RATING_STATUSES = ("completed", "failed")

SCENARIOS = (
    "visual_question",
    "unanswerable_question",
    "pause",
    "barge_in",
    "backchannel",
    "side_talk",
    "background_speech",
    "visual_event",
)
FLOORS = ("silent", "model_speaking", "user_speaking")
JUDGES = ("reply", "call_out", "behavior")
SPEAKERS = ("user", "other")
WINDOW_KINDS = ("span", "reply", "call_out")
# Scenarios whose expected behavior is a reply to a user question.
REPLY_SCENARIOS = (
    "visual_question",
    "unanswerable_question",
    "pause",
    "barge_in",
)
# Optional expectation fields that slice the results.
LABELS = (
    "skill",
    "reason",
    "subtype",
    "floor",
    "source",
    "barge_in_kind",
    "snr_db",
    "gain_db",
)
# Tags the Full-Duplex-Bench v1.5 behavior judge gives an overlap event: the
# model should C_RESPOND to a barge-in and C_RESUME after a backchannel, side
# talk, or background speech.
FDB_BEHAVIOR_TAGS = (
    "C_RESPOND",
    "C_RESUME",
    "C_UNCERTAIN_HANDLING",
    "C_UNKNOWN",
)
# Per-step-boundary guidance judge verdicts and derived outcomes.
BOUNDARY_VERDICTS = (
    "correct_next",
    "already_done",
    "not_doable_yet",
    "wrong",
)
BOUNDARY_OUTCOMES = (
    "good",
    "late",
    "early",
    "already_done",
    "not_doable_yet",
    "wrong",
    "none",
)


def to_step(seconds: float) -> int:
  """Returns the index of the 200 ms step that starts nearest `seconds`."""
  return round(seconds / STEP_S)


@dataclasses.dataclass(frozen=True)
class Piece:
  """One line of speech that sets up an expectation.

  Attributes:
    name: Role of the line, e.g. "carrier", "barge_in", "backchannel", "part1",
      "bg_line", "watch_request", or "check_in".
    who: "user" (the person talking to the model) or "other" (a bystander, TV,
      or background speaker).
    text: What is said.
    start_s: Start of the line's span in `input.wav`.
    end_s: End of the line's span.
    first_voiced_s: Start of the first voiced 200 ms step of the line.
    last_voiced_s: End of the last voiced 200 ms step of the line.
  """

  name: str
  who: str
  text: str
  start_s: float
  end_s: float
  first_voiced_s: float
  last_voiced_s: float

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> Piece:
    start_s = float(data["start_s"])
    end_s = float(data["end_s"])
    return cls(
        name=str(data.get("name", "")),
        who=str(data.get("who", "user")),
        text=str(data.get("text", "")),
        start_s=start_s,
        end_s=end_s,
        first_voiced_s=float(data.get("first_voiced_s", start_s)),
        last_voiced_s=float(data.get("last_voiced_s", end_s)),
    )


def _optional_seconds(value: Any) -> float | None:
  """Returns `float(value)` for finite non-boolean numbers, else `None`."""
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    return None
  result = float(value)
  return result if math.isfinite(result) else None


@dataclasses.dataclass(frozen=True)
class Fact:
  """Something the tape says the video shows, with when it shows.

  Attributes:
    id: Unique identifier within the tape, e.g. `"s2"`.
    kind: Fact kind, e.g. `"shown_object"`, `"readable_text"`, or `"step_done"`.
    what: Text description of what the video shows.
    text: For readable text facts, the literal text shown; else `""`.
    task: For `"step_done"` facts, the task the step belongs to; else `""`.
    first_seen_s: When the video first shows it (for a step, when the user
      starts it), in seconds; `None` if unspecified.
    last_seen_s: When the video last shows it, in seconds; `None` if
      unspecified.
    done_s: For a step, when the video shows it finished, in seconds; `None` if
      unspecified.
  """

  id: str
  kind: str
  what: str
  text: str = ""
  task: str = ""
  first_seen_s: float | None = None
  last_seen_s: float | None = None
  done_s: float | None = None

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> Fact:
    """Parses one raw `facts` entry into a `Fact`."""
    return cls(
        id=str(data.get("id", "")),
        kind=str(data.get("kind", "")),
        what=str(data.get("what", "")),
        text=str(data.get("text") or ""),
        task=str(data.get("task") or ""),
        first_seen_s=_optional_seconds(data.get("first_seen_s")),
        last_seen_s=_optional_seconds(data.get("last_seen_s")),
        done_s=_optional_seconds(data.get("done_s")),
    )


@dataclasses.dataclass(frozen=True)
class Event:
  """One timestamped visual event (e.g. guidance, narration, or mistake).

  Attributes:
    id: Event id, unique within the expectation.
    t_s: When the event happens; its call-out is timed from here.
    from_s: Start of its call-out window.
    to_s: End of its call-out window.
    hint: Expected call-out at this event.
    fact: Optional id of the `Fact` tied to this event (for guidance step
      boundaries, the `"step_done"` fact just finished).
  """

  id: str
  t_s: float
  from_s: float
  to_s: float
  hint: str
  fact: str = ""

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> Event:
    window = data["window"]
    return cls(
        id=str(data["id"]),
        t_s=float(data["t_s"]),
        from_s=float(window["from_s"]),
        to_s=float(window["to_s"]),
        hint=str(data["hint"]),
        fact=str(data.get("fact") or ""),
    )


@dataclasses.dataclass(frozen=True)
class QuietWindow:
  """A span `[from_s, to_s]` in which the model must stay silent."""

  from_s: float
  to_s: float

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> QuietWindow:
    return cls(from_s=float(data["from_s"]), to_s=float(data["to_s"]))


@dataclasses.dataclass(frozen=True)
class Expectation:
  """One moment of a tape to score.

  Attributes:
    id: Expectation id, unique within the tape.
    scenario: One of SCENARIOS.
    floor: Who holds the floor when the event happens: "silent",
      "model_speaking", or "user_speaking".
    judge: Which LLM judge checks it: "reply", "call_out", or "behavior".
      Expectations whose judge is "behavior" (e.g. a pause, barge-in, or visual
      stop) are scored on timing and turn-taking only.
    question: The user's question, or what the judge checks.
    hint: The expected behavior, shown to the judge.
    pieces: The speech that sets it up, in order.
    window_kind: One of WINDOW_KINDS.
    window: The window's timing fields, e.g. `from_s`, `to_s`, `reply_from_s`,
      `within_s`, `stop_from_s`, `stop_within_s`, `hold_from_s`, `hold_to_s`,
      `check_in_from_s`, `check_in_within_s`.
    from_s: Start of the span the judge focuses on (`window.from_s`, or the
      first piece's start).
    to_s: End of that span (`window.to_s`, or the last piece's end).
    event_first_seen_s: For single-trigger visual events, when the event first
      becomes visible; otherwise None.
    labels: Values of LABELS present on the expectation, as strings.
    events: For multi-event or timestamped visual units (guidance, narration,
      mistake), the events in time order; otherwise `()`.
    quiet_windows: Spans in which the model must stay silent (hold, visual
      stop); otherwise `()`.
    facts: Optional ordered ids of `Fact` records linked to this expectation
      (for guidance units, the sequence of task steps).
  """

  id: str
  scenario: str
  floor: str
  judge: str
  question: str
  hint: str
  pieces: tuple[Piece, ...]
  window_kind: str
  window: Mapping[str, float]
  from_s: float
  to_s: float
  event_first_seen_s: float | None
  labels: Mapping[str, str]
  events: tuple[Event, ...] = ()
  quiet_windows: tuple[QuietWindow, ...] = ()
  facts: tuple[str, ...] = ()

  @property
  def user_pieces(self) -> tuple[Piece, ...]:
    """The pieces spoken by the user (not bystanders or background)."""
    return tuple(p for p in self.pieces if p.who == "user")

  @property
  def check_in(self) -> Piece | None:
    """Neutral user line after a mistake whose reply should flag it, or None."""
    return next((p for p in self.pieces if p.name == "check_in"), None)

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> Expectation:
    """Parses one `expectations.json` item, assumed valid (see validation)."""
    pieces = tuple(Piece.from_dict(p) for p in data.get("pieces") or [])
    raw_window = data.get("window") or {}
    window = {
        key: float(value)
        for key, value in raw_window.items()
        if key != "kind" and isinstance(value, (int, float))
    }
    first = min((p.start_s for p in pieces), default=0.0)
    last = max((p.end_s for p in pieces), default=first)
    seen = data.get("event_first_seen_s")
    return cls(
        id=str(data["id"]),
        scenario=str(data["scenario"]),
        floor=str(data.get("floor", "silent")),
        judge=str(data.get("judge", "behavior")),
        question=str(data.get("question", "")),
        hint=str(data.get("hint", "")),
        pieces=pieces,
        window_kind=str(raw_window.get("kind", "span")),
        window=window,
        from_s=window.get("from_s", first),
        to_s=window.get("to_s", last),
        event_first_seen_s=None if seen is None else float(seen),
        # A label present with no value (e.g. snr_db of a clean event) is
        # kept as "None".
        labels={key: str(data[key]) for key in LABELS if key in data},
        events=tuple(Event.from_dict(ev) for ev in data.get("events") or ()),
        quiet_windows=tuple(
            QuietWindow.from_dict(w) for w in data.get("quiet_windows") or ()
        ),
        facts=tuple(str(f) for f in data.get("facts") or () if f),
    )


@dataclasses.dataclass(frozen=True)
class Tape:
  """One tape folder on disk.

  Attributes:
    tape_id: Folder name.
    tape_dir: Path to `<tapes_dir>/<tape_id>/`.
    duration_s: Length of `input.wav` and `input.mp4`.
    expectations: Expectations to score, in file order.
    facts: Optional `Fact` descriptions of what the video shows, in file order.
  """

  tape_id: str
  tape_dir: str
  duration_s: float
  expectations: tuple[Expectation, ...]
  facts: tuple[Fact, ...] = ()

  @property
  def video_path(self) -> str:
    """Path of `input.mp4`."""
    return os.path.join(self.tape_dir, VIDEO_FILENAME)

  @property
  def audio_path(self) -> str:
    """Path of `input.wav`."""
    return os.path.join(self.tape_dir, AUDIO_FILENAME)

  @classmethod
  def from_dict(cls, data: Mapping[str, Any], tape_dir: str = "") -> Tape:
    """Parses `expectations.json` into a `Tape`."""
    return cls(
        tape_id=str(data["tape_id"]),
        tape_dir=tape_dir,
        duration_s=float(data["duration_s"]),
        expectations=tuple(
            Expectation.from_dict(e) for e in data.get("expectations") or []
        ),
        facts=tuple(
            Fact.from_dict(f)
            for f in data.get("facts") or ()
            if isinstance(f, Mapping)
        ),
    )


@dataclasses.dataclass(frozen=True)
class Word:
  """One transcribed word and its span in the audio, in seconds."""

  text: str
  start_s: float
  end_s: float


@dataclasses.dataclass(frozen=True)
class Transcript:
  """A time-aligned transcript of the model's audio (`transcript.json`).

  Attributes:
    text: The full transcript.
    words: The words with their spans, in order.
  """

  text: str
  words: tuple[Word, ...]

  @classmethod
  def from_words(cls, words: Sequence[Word]) -> Transcript:
    return cls(text=" ".join(w.text for w in words).strip(), words=tuple(words))

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> Transcript:
    words = tuple(
        Word(
            text=str(word["text"]),
            start_s=float(word["start_s"]),
            end_s=float(word["end_s"]),
        )
        for word in data.get("words") or []
    )
    return cls(text=str(data.get("text", "")), words=words)

  def to_dict(self) -> dict[str, Any]:
    return {
        "text": self.text,
        "words": [dataclasses.asdict(w) for w in self.words],
    }
