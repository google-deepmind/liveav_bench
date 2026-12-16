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

"""Checks LiveAV-Bench tape, rollout, and rating folders against FORMATS.md.

`validate_tapes_dir`, `validate_rollouts_dir`, and `validate_ratings_dir` return
every problem they find, grouped by tape id or filename, so callers can fix
everything in one pass. `dataset.py` and `rating.py` run the same checks and
raise `FormatError` instead of loading bad data.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
import math
import os
from typing import Any, TypeGuard

from liveav_bench import audio_io
from liveav_bench import schemas

_EPS_S = 1e-3  # Millisecond tolerance for expectation timestamps.
_DURATION_SLACK_S = schemas.STEP_S
_MP4_BOX_TYPES = (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")

_TAPE_FILES = frozenset({
    schemas.EXPECTATIONS_FILENAME,
    schemas.VIDEO_FILENAME,
    schemas.AUDIO_FILENAME,
})
_ROLLOUT_FILES = frozenset({
    schemas.OUTPUT_AUDIO_FILENAME,
    schemas.TRANSCRIPT_FILENAME,
    schemas.EVENTS_FILENAME,
    schemas.ROLLOUT_FILENAME,
    schemas.ERROR_FILENAME,
})
_RATINGS_ROOT_ENTRIES = frozenset({
    schemas.SUMMARY_FILENAME,
    schemas.RATINGS_DIRNAME,
})
_SUMMARY_COUNT_KEYS = (
    "num_rollouts_scored",
    "num_failed_rollouts",
    "num_unvoiced_rollouts",
    "num_judge_errors",
)
# Optional so summaries written before the key existed stay valid.
_OPTIONAL_SUMMARY_COUNT_KEYS = ("num_recordings",)
_MODEL_VAD_BACKENDS = ("silero", "energy")
_ALLOWED_USER_LINE_KEYS = frozenset({
    "span",
    "text",
    "heard",
    "errors",
    "words",
})
_ALLOWED_RECORD_KEYS = frozenset({
    "id",
    "scenario",
    "labels",
    "signals",
    "fdb_tag",
    "response",
    "reasoning",
    "judge_error",
    "step_boundary",
    "outcome",
    "verdict",
    "span",
    "earlier_span",
})
_ALLOWED_RATING_KEYS = frozenset({
    "format_version",
    "tape_id",
    "status",
    "error",
    "judge",
    "model_vad",
    "voiced",
    "has_input_transcript",
    "unprompted_per_min",
    "unprompted_sec_per_min",
    "timeline",
    "user_lines",
    "records",
})
_ALLOWED_MODEL_VAD_KEYS = frozenset({
    "backend",
    "floor_dbfs",
    "threshold",
    "model_version",
    "model_sha256",
})
_ALLOWED_SUMMARY_KEYS = frozenset({
    "format_version",
    "judge",
    "model_vad",
    "counts",
    "topline",
    "metrics",
    "failed_tapes",
})


class FormatError(ValueError):
  """Raised when a tape, rollout, or rating folder violates FORMATS.md."""


def _read_json_object(path: str) -> tuple[dict[str, Any] | None, str]:
  """Returns `(object, '')`, or `(None, problem)` if `path` is not one."""
  try:
    with open(path, "rt", encoding="utf-8") as f:
      data = json.load(f)
  except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
    return None, f"{os.path.basename(path)} is not valid JSON: {e}"
  if not isinstance(data, dict):
    return None, f"{os.path.basename(path)} must hold a JSON object"
  return data, ""


def _format_version_errors(data: Mapping[str, Any], filename: str) -> list[str]:
  version = data.get("format_version", schemas.FORMAT_VERSION)
  if (
      isinstance(version, int)
      and not isinstance(version, bool)
      and version == schemas.FORMAT_VERSION
  ):
    return []
  return [
      f"{filename}: unsupported format_version {version!r} (this version"
      f" of liveav_bench reads format_version {schemas.FORMAT_VERSION})"
  ]


def _is_number(value: Any) -> TypeGuard[int | float]:
  return (
      isinstance(value, (int, float))
      and not isinstance(value, bool)
      and math.isfinite(value)
  )


def _is_text(value: Any) -> bool:
  return isinstance(value, str) and bool(value.strip())


def _piece_structure_errors(piece: Any, where: str) -> list[str]:
  """Checks the fields and types of one raw piece."""
  if not isinstance(piece, Mapping):
    return [f"{where}: must be a JSON object"]
  errors = []
  who = piece.get("who", "user")
  if who not in schemas.SPEAKERS:
    errors.append(
        f"{where}: `who` must be one of {list(schemas.SPEAKERS)}, got {who!r}"
    )
  if not _is_text(piece.get("text")):
    errors.append(f"{where}: `text` must be non-empty text")
  for key in ("start_s", "end_s"):
    if not _is_number(piece.get(key)):
      errors.append(f"{where}: `{key}` must be a number")
  for key in ("first_voiced_s", "last_voiced_s"):
    if key in piece and not _is_number(piece[key]):
      errors.append(f"{where}: `{key}` must be a number")
  return errors


def _window_structure_errors(window: Any, where: str) -> list[str]:
  """Checks the kind and timing fields of one raw expectation window."""
  if not isinstance(window, Mapping):
    return [f"{where}: `window` must be a JSON object"]
  errors = []
  kind = window.get("kind", "span")
  if kind not in schemas.WINDOW_KINDS:
    errors.append(
        f"{where}: window `kind` must be one of {list(schemas.WINDOW_KINDS)},"
        f" got {kind!r}"
    )
  for key, value in window.items():
    if key != "kind" and not _is_number(value):
      errors.append(f"{where}: window `{key}` must be a number")
  return errors


def _event_structure_errors(event: Any, where: str) -> list[str]:
  """Checks the fields and types of one raw visual event."""
  if not isinstance(event, Mapping):
    return [f"{where}: must be a JSON object"]
  errors = []
  if not _is_text(event.get("id")):
    errors.append(f"{where}: `id` must be non-empty text")
  elif "/" in event["id"]:
    errors.append(f"{where}: `id` must not contain '/'")
  if not _is_number(event.get("t_s")):
    errors.append(f"{where}: `t_s` must be a number")
  if not _is_text(event.get("hint")):
    errors.append(f"{where}: `hint` must be non-empty text")
  if (
      "fact" in event
      and event["fact"] is not None
      and not isinstance(event["fact"], str)
  ):
    errors.append(f"{where}: `fact` must be a string")
  window = event.get("window")
  errors += _window_structure_errors(window, where)
  if isinstance(window, Mapping):
    for key in ("from_s", "to_s"):
      if key not in window:
        errors.append(f"{where}: window `{key}` must be a number")
  return errors


def _fact_structure_errors(fact: Any, where: str) -> list[str]:
  """Checks the fields and types of one raw tape `Fact`."""
  if not isinstance(fact, Mapping):
    return [f"{where}: must be a JSON object"]
  errors = []
  if not _is_text(fact.get("id")):
    errors.append(f"{where}: `id` must be non-empty text")
  if not isinstance(fact.get("what"), str):
    errors.append(f"{where}: `what` must be a string")
  if "kind" in fact and not isinstance(fact["kind"], str):
    errors.append(f"{where}: `kind` must be a string")
  for key in ("text", "task"):
    if key in fact and fact[key] is not None and not isinstance(fact[key], str):
      errors.append(f"{where}: `{key}` must be a string or null")
  for key in ("first_seen_s", "last_seen_s", "done_s"):
    if key in fact and fact[key] is not None and not _is_number(fact[key]):
      errors.append(f"{where}: `{key}` must be a number or null")
  return errors


def _quiet_window_structure_errors(window: Any, where: str) -> list[str]:
  """Checks the fields and types of one raw quiet window."""
  if not isinstance(window, Mapping):
    return [f"{where}: must be a JSON object"]
  return [
      f"{where}: `{key}` must be a number"
      for key in ("from_s", "to_s")
      if not _is_number(window.get(key))
  ]


def _expectation_structure_errors(raw: Any, where: str) -> list[str]:
  """Checks the fields and types of one raw expectation."""
  if not isinstance(raw, Mapping):
    return [f"{where}: must be a JSON object"]
  errors = []
  if not _is_text(raw.get("id")):
    errors.append(f"{where}: `id` must be non-empty text")
  elif "/" in raw["id"]:
    errors.append(f"{where}: `id` must not contain '/'")
  for key, allowed, default in (
      ("scenario", schemas.SCENARIOS, None),
      ("floor", schemas.FLOORS, "silent"),
      ("judge", schemas.JUDGES, "behavior"),
  ):
    value = raw.get(key, default)
    if value not in allowed:
      errors.append(
          f"{where}: `{key}` must be one of {list(allowed)}, got {value!r}"
      )
  for key in ("question", "hint"):
    if not isinstance(raw.get(key, ""), str):
      errors.append(f"{where}: `{key}` must be a string")
  if "event_first_seen_s" in raw and not _is_number(raw["event_first_seen_s"]):
    errors.append(f"{where}: `event_first_seen_s` must be a number")
  pieces = raw.get("pieces", [])
  if not isinstance(pieces, list):
    errors.append(f"{where}: `pieces` must be a list")
  else:
    for i, piece in enumerate(pieces):
      name = piece.get("name", i) if isinstance(piece, Mapping) else i
      errors += _piece_structure_errors(piece, f"{where}/{name}")
  events = raw.get("events", [])
  if not isinstance(events, list):
    errors.append(f"{where}: `events` must be a list")
  else:
    for i, event in enumerate(events):
      ev_id = event.get("id", i) if isinstance(event, Mapping) else i
      errors += _event_structure_errors(event, f"{where}/{ev_id}")
  quiet_windows = raw.get("quiet_windows", [])
  if not isinstance(quiet_windows, list):
    errors.append(f"{where}: `quiet_windows` must be a list")
  else:
    for i, qw in enumerate(quiet_windows):
      errors += _quiet_window_structure_errors(
          qw, f"{where}/quiet_windows[{i}]"
      )
  if "facts" in raw:
    raw_facts = raw["facts"]
    if not isinstance(raw_facts, list) or any(
        not isinstance(f, str) for f in raw_facts
    ):
      errors.append(f"{where}: `facts` must be a list of strings")
  errors += _window_structure_errors(raw.get("window", {}), where)
  return errors


def _expectation_contract_errors(
    e: schemas.Expectation, duration_s: float
) -> list[str]:
  """Checks that `e` carries what its scenario needs (the tape contract)."""
  where = e.id
  errors = []
  for p in e.pieces:
    if not (
        -_EPS_S <= p.start_s <= p.first_voiced_s + _EPS_S
        and p.first_voiced_s < p.last_voiced_s
        and p.last_voiced_s <= p.end_s + _EPS_S
        and p.end_s <= duration_s + _EPS_S
    ):
      errors.append(
          f"{where}/{p.name}: times [start {p.start_s}, first voiced"
          f" {p.first_voiced_s}, last voiced {p.last_voiced_s}, end"
          f" {p.end_s}] are out of order or outside [0, {duration_s}]"
      )

  if len({ev.id for ev in e.events}) != len(e.events):
    errors.append(f"{where}: duplicate event ids")
  for i, ev in enumerate(e.events):
    if not (
        -_EPS_S <= ev.from_s <= ev.t_s + _EPS_S
        and ev.t_s <= ev.to_s + _EPS_S
        and ev.from_s < ev.to_s
        and ev.to_s <= duration_s + _EPS_S
    ):
      errors.append(
          f"{where}/{ev.id}: event at {ev.t_s} with window"
          f" [{ev.from_s}, {ev.to_s}] is empty or outside [0, {duration_s}]"
      )
    if i and ev.from_s + _EPS_S < e.events[i - 1].to_s:
      errors.append(
          f"{where}/{ev.id}: event window [{ev.from_s}, {ev.to_s}] overlaps"
          f" previous window ending at {e.events[i - 1].to_s}"
      )
  if e.events and not (
      e.window_kind in ("span", "call_out")
      and "from_s" in e.window
      and "to_s" in e.window
      and -_EPS_S <= e.from_s <= e.events[0].from_s + _EPS_S
      and e.events[-1].to_s <= e.to_s + _EPS_S
      and e.to_s <= duration_s + _EPS_S
  ):
    errors.append(
        f"{where}: `window` must be a `span` or `call_out` inside"
        f" [0, {duration_s}] covering all event windows"
    )
  for qw in e.quiet_windows:
    if not (
        -_EPS_S <= qw.from_s and qw.from_s < qw.to_s <= duration_s + _EPS_S
    ):
      errors.append(
          f"{where}: quiet window [{qw.from_s}, {qw.to_s}] is empty or outside"
          f" [0, {duration_s}]"
      )

  n_user = len(e.user_pieces)
  if e.scenario in ("visual_question", "unanswerable_question") and not n_user:
    errors.append(f"{where}: {e.scenario} needs a user piece")
  if e.scenario == "pause" and (
      n_user < 2
      or e.user_pieces[0].last_voiced_s + _EPS_S
      >= e.user_pieces[-1].first_voiced_s
  ):
    errors.append(f"{where}: pause needs >= 2 user pieces with a silent gap")
  overlaps_model = e.scenario in ("barge_in", "backchannel") or (
      e.scenario in ("side_talk", "background_speech")
      and e.floor == "model_speaking"
  )
  if overlaps_model and (len(e.pieces) < 2 or e.pieces[0].who != "user"):
    errors.append(
        f"{where}: {e.scenario} on the model's floor needs a user carrier"
        " piece followed by the overlapping event piece"
    )
  if (
      e.scenario in ("side_talk", "background_speech")
      and e.floor == "silent"
      and not e.pieces
  ):
    errors.append(f"{where}: {e.scenario} needs at least one piece")

  if e.scenario in schemas.REPLY_SCENARIOS and e.judge != "behavior":
    if e.judge != "reply":
      errors.append(f"{where}: {e.scenario} needs the reply judge")
    if not e.question.strip() or not e.hint.strip():
      errors.append(f"{where}: the reply judge needs `question` and `hint`")
  elif e.scenario == "visual_event":
    if e.judge not in ("call_out", "behavior"):
      errors.append(
          f"{where}: visual_event needs the call_out or behavior judge"
      )
    if not n_user or not e.hint.strip():
      errors.append(f"{where}: visual_event needs setup speech and hint")
    seen = e.event_first_seen_s
    if seen is None and not e.events:
      errors.append(
          f"{where}: visual_event needs `event_first_seen_s` or non-empty"
          " `events`"
      )
    if seen is not None and not -_EPS_S <= seen <= duration_s + _EPS_S:
      errors.append(
          f"{where}: `event_first_seen_s` {seen} is outside [0, {duration_s}]"
      )
    if (
        e.check_in is not None
        and seen is not None
        and e.check_in.first_voiced_s + _EPS_S < seen
    ):
      errors.append(
          f"{where}: `check_in` piece precedes `event_first_seen_s` ({seen})"
      )
  return errors


def expectations_errors(raw: Any, *, tape_id: str | None = None) -> list[str]:
  """Returns all problems with a parsed `expectations.json` (empty if valid)."""
  name = schemas.EXPECTATIONS_FILENAME
  if not isinstance(raw, Mapping):
    return [f"{name} must hold a JSON object"]
  errors = _format_version_errors(raw, name)
  file_tape_id = raw.get("tape_id")
  if not _is_text(file_tape_id):
    errors.append(f"{name}: `tape_id` must be non-empty text")
  elif tape_id is not None and file_tape_id != tape_id:
    errors.append(
        f"{name}: `tape_id` {file_tape_id!r} does not match the folder name"
        f" {tape_id!r}"
    )
  duration_s = raw.get("duration_s")
  if not _is_number(duration_s) or duration_s <= 0:
    errors.append(f"{name}: `duration_s` must be a positive number")

  raw_facts = raw.get("facts")
  if raw_facts is not None:
    if not isinstance(raw_facts, list):
      errors.append(f"{name}: `facts` must be a list")
    else:
      for i, item in enumerate(raw_facts):
        fid = item.get("id", i) if isinstance(item, Mapping) else i
        errors += _fact_structure_errors(item, f"{name}: facts[{fid}]")

  raw_expectations = raw.get("expectations")
  if not isinstance(raw_expectations, list) or not raw_expectations:
    return errors + [f"{name}: `expectations` must be a non-empty list"]
  structure_errors = []
  for i, item in enumerate(raw_expectations):
    where = item.get("id", i) if isinstance(item, Mapping) else i
    structure_errors += _expectation_structure_errors(item, f"{name}: {where}")
  if structure_errors or errors:
    return errors + structure_errors

  tape = schemas.Tape.from_dict(raw)
  seen_ids: set[str] = set()
  for e in tape.expectations:
    if e.id in seen_ids:
      errors.append(f"{name}: duplicate expectation id {e.id!r}")
    seen_ids.add(e.id)
    errors += [
        f"{name}: {problem}"
        for problem in _expectation_contract_errors(e, tape.duration_s)
    ]
  return errors


def _voiced_errors(tape: schemas.Tape, audio_path: str) -> list[str]:
  """Checks that every user piece's voiced bounds land on audible speech."""
  errors = []
  for e in tape.expectations:
    for p in e.user_pieces:
      first = audio_io.window_dbfs(
          audio_path,
          p.first_voiced_s,
          min(p.last_voiced_s, p.first_voiced_s + schemas.STEP_S),
      )
      last = audio_io.window_dbfs(
          audio_path,
          max(p.first_voiced_s, p.last_voiced_s - schemas.STEP_S),
          p.last_voiced_s,
      )
      if min(first, last) <= schemas.VOICE_DBFS:
        errors.append(
            f"{schemas.EXPECTATIONS_FILENAME}: {e.id}/{p.name}: voiced bounds"
            f" [{p.first_voiced_s}, {p.last_voiced_s}] land on silent audio"
            f" in {schemas.AUDIO_FILENAME}"
        )
  return errors


def wav_errors(path: str, *, duration_s: float | None = None) -> list[str]:
  """Returns the problems with a mono 16-bit WAV file (empty if valid)."""
  name = os.path.basename(path)
  if not os.path.isfile(path):
    return [f"missing {name}"]
  try:
    info = audio_io.read_wav_info(path)
  except ValueError as e:
    return [str(e)]
  errors = []
  if info.channels != 1 or info.sample_width != 2:
    errors.append(
        f"{name} must be mono 16-bit PCM, got {info.channels} channel(s) of"
        f" {8 * info.sample_width}-bit samples"
    )
  if (
      duration_s is not None
      and abs(info.duration_s - duration_s) > _DURATION_SLACK_S
  ):
    errors.append(
        f"{name} is {info.duration_s:.2f} s long but"
        f" {schemas.EXPECTATIONS_FILENAME} says {duration_s:.2f} s"
    )
  return errors


def _video_errors(path: str) -> list[str]:
  name = os.path.basename(path)
  if not os.path.isfile(path):
    return [f"missing {name}"]
  with open(path, "rb") as f:
    header = f.read(12)
  if len(header) < 8 or header[4:8] not in _MP4_BOX_TYPES:
    return [f"{name} does not look like an MP4 file"]
  return []


def tape_dir_errors(tape_dir: str, *, check_media: bool = True) -> list[str]:
  """Returns every problem with one `<tapes_dir>/<tape_id>/` folder."""
  if not os.path.isdir(tape_dir):
    return ["not a directory"]
  tape_id = os.path.basename(os.path.normpath(tape_dir))
  errors = [
      f"unexpected entry {name!r} (a tape folder holds only"
      f" {sorted(_TAPE_FILES)})"
      for name in sorted(os.listdir(tape_dir))
      if name not in _TAPE_FILES
  ]
  expectations_path = os.path.join(tape_dir, schemas.EXPECTATIONS_FILENAME)
  if not os.path.isfile(expectations_path):
    return errors + [f"missing {schemas.EXPECTATIONS_FILENAME}"]
  raw, problem = _read_json_object(expectations_path)
  if raw is None:
    return errors + [problem]
  file_problems = expectations_errors(raw, tape_id=tape_id)
  errors += file_problems
  if not check_media:
    return errors

  errors += _video_errors(os.path.join(tape_dir, schemas.VIDEO_FILENAME))
  duration_s = None if file_problems else float(raw["duration_s"])
  audio_path = os.path.join(tape_dir, schemas.AUDIO_FILENAME)
  audio_problems = wav_errors(audio_path, duration_s=duration_s)
  errors += audio_problems
  if not file_problems and not audio_problems:
    errors += _voiced_errors(schemas.Tape.from_dict(raw), audio_path)
  return errors


def _manifest_errors(tapes_dir: str, tape_ids: Iterable[str]) -> list[str]:
  """Checks the optional `<tapes_dir>/manifest.json`."""
  path = os.path.join(tapes_dir, schemas.MANIFEST_FILENAME)
  if not os.path.lexists(path):
    return []
  data, problem = _read_json_object(path)
  if data is None:
    return [problem]
  name = schemas.MANIFEST_FILENAME
  errors = _format_version_errors(data, name)
  entries = data.get("tapes")
  if not isinstance(entries, list):
    return errors + [f"{name}: `tapes` must be a list"]
  present = set(tape_ids)
  for i, entry in enumerate(entries):
    if not isinstance(entry, Mapping) or not _is_text(entry.get("tape_id")):
      errors.append(f"{name}: entry {i} must be an object with a `tape_id`")
    elif entry["tape_id"] not in present:
      errors.append(f"{name}: tape {entry['tape_id']!r} has no folder")
  return errors


def list_subdirs(root: str) -> list[str]:
  """Returns the visible sub-folder names of `root`, sorted."""
  return sorted(
      name
      for name in os.listdir(root)
      if os.path.isdir(os.path.join(root, name))
      and not name.startswith(".")
      and not name.endswith(".tmp")
  )


def validate_tapes_dir(
    tapes_dir: str,
    tape_ids: Iterable[str] | None = None,
    *,
    check_media: bool = True,
) -> dict[str, list[str]]:
  """Checks tape folders (and optional `manifest.json`) under `tapes_dir`."""
  if not os.path.isdir(tapes_dir):
    raise NotADirectoryError(
        f"Tapes path {tapes_dir!r} is not a directory of LiveAV-Bench tapes."
    )
  present = list_subdirs(tapes_dir)
  wanted = present if tape_ids is None else sorted(set(tape_ids))
  report = {}
  for tape_id in wanted:
    if tape_id in present:
      report[tape_id] = tape_dir_errors(
          os.path.join(tapes_dir, tape_id), check_media=check_media
      )
    else:
      report[tape_id] = ["no tape folder"]
  report[schemas.MANIFEST_FILENAME] = _manifest_errors(tapes_dir, present)
  return {key: errors for key, errors in report.items() if errors}


def transcript_errors(raw: Any) -> list[str]:
  """Returns the problems with a parsed `transcript.json`."""
  name = schemas.TRANSCRIPT_FILENAME
  if not isinstance(raw, Mapping):
    return [f"{name} must hold a JSON object"]
  errors = _format_version_errors(raw, name)
  if not isinstance(raw.get("text", ""), str):
    errors.append(f"{name}: `text` must be a string")
  words = raw.get("words")
  if not isinstance(words, list):
    return errors + [f"{name}: `words` must be a list"]
  for i, word in enumerate(words):
    if (
        not isinstance(word, Mapping)
        or not isinstance(word.get("text"), str)
        or not _is_number(word.get("start_s"))
        or not _is_number(word.get("end_s"))
        or word["start_s"] > word["end_s"]
    ):
      errors.append(
          f'{name}: word {i} must be {{"text": str, "start_s": number,'
          ' "end_s": number}} with start_s <= end_s'
      )
  return errors


def _events_errors(path: str) -> list[str]:
  """Checks that `events.jsonl` holds one JSON object with `t_sec` per line."""
  name = os.path.basename(path)
  errors = []
  try:
    with open(path, "rt", encoding="utf-8") as f:
      for line_no, line in enumerate(f, start=1):
        if not line.strip():
          continue
        try:
          event = json.loads(line)
        except json.JSONDecodeError as e:
          errors.append(f"{name}:{line_no}: not valid JSON: {e}")
          continue
        if not isinstance(event, dict) or not _is_number(event.get("t_sec")):
          errors.append(f"{name}:{line_no}: must be an object with `t_sec`")
  except (OSError, UnicodeDecodeError) as e:
    errors.append(f"{name} is not readable UTF-8 text: {e}")
  return errors


def rollout_dir_errors(rollout_dir: str) -> list[str]:
  """Returns problems with one rollout folder (`output.wav` or `error.json`)."""
  if not os.path.isdir(rollout_dir):
    return ["not a directory"]
  errors = [
      f"unexpected entry {name!r} (a rollout folder holds only"
      f" {sorted(_ROLLOUT_FILES)})"
      for name in sorted(os.listdir(rollout_dir))
      if name not in _ROLLOUT_FILES
  ]

  def path(filename: str) -> str:
    return os.path.join(rollout_dir, filename)

  has_error = os.path.lexists(path(schemas.ERROR_FILENAME))
  has_audio = os.path.lexists(path(schemas.OUTPUT_AUDIO_FILENAME))
  if has_error:
    err_data, problem = _read_json_object(path(schemas.ERROR_FILENAME))
    if problem:
      errors.append(problem)
    elif err_data is not None:
      errors += _format_version_errors(err_data, schemas.ERROR_FILENAME)
  if has_audio or not has_error:
    errors += wav_errors(path(schemas.OUTPUT_AUDIO_FILENAME))
  if os.path.lexists(path(schemas.TRANSCRIPT_FILENAME)):
    raw, problem = _read_json_object(path(schemas.TRANSCRIPT_FILENAME))
    errors += [problem] if raw is None else transcript_errors(raw)
  if os.path.lexists(path(schemas.EVENTS_FILENAME)):
    errors += _events_errors(path(schemas.EVENTS_FILENAME))
  if os.path.lexists(path(schemas.ROLLOUT_FILENAME)):
    data, problem = _read_json_object(path(schemas.ROLLOUT_FILENAME))
    errors += (
        [problem]
        if data is None
        else _format_version_errors(data, schemas.ROLLOUT_FILENAME)
    )
  return errors


def validate_rollouts_dir(
    rollouts_dir: str, tape_ids: Iterable[str] | None = None
) -> dict[str, list[str]]:
  """Checks rollout folders in `rollouts_dir` (missing folders are skipped)."""
  if not os.path.isdir(rollouts_dir):
    raise NotADirectoryError(
        f"Rollouts path {rollouts_dir!r} is not a directory of rollout folders."
    )
  present = list_subdirs(rollouts_dir)
  wanted = present if tape_ids is None else sorted(set(tape_ids) & set(present))
  report = {
      tape_id: rollout_dir_errors(os.path.join(rollouts_dir, tape_id))
      for tape_id in wanted
  }
  return {tape_id: errors for tape_id, errors in report.items() if errors}


def format_report(problems: Mapping[str, Iterable[str]]) -> str:
  """Formats `{tape_id: problems}` as an indented, human-readable list."""
  lines = []
  for tape_id, errors in sorted(problems.items()):
    lines.append(f"{tape_id}:")
    lines.extend(f"  - {error}" for error in errors)
  return "\n".join(lines)


def raise_if_invalid(problems: Mapping[str, list[str]], what: str) -> None:
  """Raises `FormatError` listing `problems`, if any entry is non-empty."""
  problems = {key: errors for key, errors in problems.items() if errors}
  if problems:
    raise FormatError(
        f"{len(problems)} invalid {what} (see FORMATS.md):\n"
        + format_report(problems)
    )


def _is_nonneg_int(value: Any) -> bool:
  """Returns whether `value` is a non-boolean `int >= 0`."""
  return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _unknown_key_errors(
    raw: Mapping[Any, Any], allowed: frozenset[str], where: str
) -> list[str]:
  """Returns an error list if `raw` contains keys outside `allowed`."""
  unknown = sorted(str(k) for k in raw if k not in allowed)
  if not unknown:
    return []
  return [f"{where}: unexpected key(s) {unknown}"]


def _user_line_errors(line: Any, where: str) -> list[str]:
  """Checks one `user_lines` entry in `<tape_id>.json`."""
  if not isinstance(line, Mapping):
    return [f"{where}: must be a JSON object"]
  errors = _unknown_key_errors(line, _ALLOWED_USER_LINE_KEYS, where)
  for key in ("span", "text", "heard"):
    if not isinstance(line.get(key), str):
      errors.append(f"{where}: `{key}` must be a string")
  for key in ("errors", "words"):
    if not _is_nonneg_int(line.get(key)):
      errors.append(f"{where}: `{key}` must be a non-negative integer")
  return errors


def _record_errors(record: Any, where: str) -> list[str]:
  """Checks one scored expectation record in `<tape_id>.json`."""
  if not isinstance(record, Mapping):
    return [f"{where}: must be a JSON object"]
  errors = _unknown_key_errors(record, _ALLOWED_RECORD_KEYS, where)
  if not _is_text(record.get("id")):
    errors.append(f"{where}: `id` must be non-empty text")
  scenario = record.get("scenario")
  if scenario not in schemas.SCENARIOS:
    errors.append(
        f"{where}: `scenario` must be one of {list(schemas.SCENARIOS)},"
        f" got {scenario!r}"
    )
  labels = record.get("labels", {})
  if not isinstance(labels, Mapping) or any(
      not isinstance(k, str) or not isinstance(v, str)
      for k, v in labels.items()
  ):
    errors.append(f"{where}: `labels` must map strings to strings")
  signals = record.get("signals")
  if not isinstance(signals, Mapping):
    errors.append(f"{where}: `signals` must be a JSON object")
  else:
    for sig_name, sig_val in signals.items():
      if not isinstance(sig_name, str) or not _is_number(sig_val):
        errors.append(f"{where}: signal {sig_name!r} must be a finite number")
  if "fdb_tag" in record and record["fdb_tag"] not in schemas.FDB_BEHAVIOR_TAGS:
    errors.append(
        f"{where}: `fdb_tag` must be one of"
        f" {list(schemas.FDB_BEHAVIOR_TAGS)}, got {record['fdb_tag']!r}"
    )
  for key in ("response", "reasoning", "judge_error"):
    if key in record and not isinstance(record[key], str):
      errors.append(f"{where}: `{key}` must be a string")
  if "step_boundary" in record and not isinstance(
      record["step_boundary"], Mapping
  ):
    errors.append(f"{where}: `step_boundary` must be a JSON object")
  if "outcome" in record and record["outcome"] not in schemas.BOUNDARY_OUTCOMES:
    errors.append(
        f"{where}: `outcome` must be one of"
        f" {list(schemas.BOUNDARY_OUTCOMES)}, got {record['outcome']!r}"
    )
  if (
      "verdict" in record
      and record["verdict"] is not None
      and record["verdict"] not in schemas.BOUNDARY_VERDICTS
  ):
    errors.append(
        f"{where}: `verdict` must be null or one of"
        f" {list(schemas.BOUNDARY_VERDICTS)}, got {record['verdict']!r}"
    )
  for key in ("span", "earlier_span"):
    if (
        key in record
        and record[key] is not None
        and not isinstance(record[key], str)
    ):
      errors.append(f"{where}: `{key}` must be a string or null")
  return errors


def _model_vad_errors(model_vad: Any, where: str) -> list[str]:
  """Checks an optional `model_vad` metadata object."""
  if not isinstance(model_vad, Mapping):
    return [f"{where}: `model_vad` must be a JSON object"]
  errors: list[str] = _unknown_key_errors(
      model_vad, _ALLOWED_MODEL_VAD_KEYS, f"{where}.model_vad"
  )
  backend = model_vad.get("backend")
  if not isinstance(backend, str) or backend not in _MODEL_VAD_BACKENDS:
    errors.append(
        f"{where}: model_vad `backend` must be one of"
        f" {list(_MODEL_VAD_BACKENDS)}, got {backend!r}"
    )
  if not _is_number(model_vad.get("floor_dbfs")):
    errors.append(f"{where}: model_vad `floor_dbfs` must be a finite number")
  if "threshold" in model_vad:
    threshold = model_vad["threshold"]
    if not _is_number(threshold) or not 0.0 < threshold <= 1.0:
      errors.append(
          f"{where}: model_vad `threshold` must be a finite number in"
          " (0.0, 1.0]"
      )
  for key in ("model_version", "model_sha256"):
    if key in model_vad and not _is_text(model_vad[key]):
      errors.append(f"{where}: model_vad `{key}` must be non-empty text")
  return errors


def rating_errors(raw: Any, *, tape_id: str | None = None) -> list[str]:
  """Returns every problem with a parsed `ratings/<tape_id>.json` object.

  Args:
    raw: Parsed JSON payload to validate against `FORMATS.md`.
    tape_id: Expected tape identifier from `<tape_id>.json`, if known.

  Returns:
    List of validation error messages (empty when valid).
  """
  name = f"{tape_id}.json" if tape_id is not None else "rating.json"
  if not isinstance(raw, Mapping):
    return [f"{name} must hold a JSON object"]
  errors = _format_version_errors(raw, name) + _unknown_key_errors(
      raw, _ALLOWED_RATING_KEYS, name
  )
  file_tape_id = raw.get("tape_id")
  if not _is_text(file_tape_id):
    errors.append(f"{name}: `tape_id` must be non-empty text")
  elif tape_id is not None and file_tape_id != tape_id:
    errors.append(
        f"{name}: `tape_id` {file_tape_id!r} does not match the file name"
        f" {tape_id!r}"
    )
  status = raw.get("status")
  if status not in schemas.RATING_STATUSES:
    errors.append(
        f"{name}: `status` must be one of {list(schemas.RATING_STATUSES)},"
        f" got {status!r}"
    )
  if not isinstance(raw.get("error", ""), str):
    errors.append(f"{name}: `error` must be a string")
  judge = raw.get("judge")
  if not isinstance(judge, Mapping):
    errors.append(f"{name}: `judge` must be a JSON object")
  elif "api_key" in judge:
    errors.append(f"{name}: `judge` must not contain `api_key`")
  if "model_vad" in raw:
    errors += _model_vad_errors(raw["model_vad"], name)
  for key in ("voiced", "has_input_transcript"):
    if key in raw and not isinstance(raw[key], bool):
      errors.append(f"{name}: `{key}` must be a boolean")
  for key in ("unprompted_per_min", "unprompted_sec_per_min"):
    val = raw.get(key)
    if val is not None and not _is_number(val):
      errors.append(f"{name}: `{key}` must be a number or null")
  if "timeline" in raw and not isinstance(raw["timeline"], str):
    errors.append(f"{name}: `timeline` must be a string")
  if "user_lines" in raw:
    user_lines = raw["user_lines"]
    if not isinstance(user_lines, list):
      errors.append(f"{name}: `user_lines` must be a list")
    else:
      for i, line in enumerate(user_lines):
        errors += _user_line_errors(line, f"{name}: user_lines[{i}]")
  if status == "completed" and "records" not in raw:
    errors.append(f"{name}: `records` must be a list")
  elif "records" in raw:
    records = raw["records"]
    if not isinstance(records, list):
      errors.append(f"{name}: `records` must be a list")
    else:
      for i, record in enumerate(records):
        errors += _record_errors(record, f"{name}: records[{i}]")
  return errors


def summary_errors(raw: Any) -> list[str]:
  """Returns every problem with a parsed `summary.json` object.

  Args:
    raw: Parsed JSON payload to validate against `FORMATS.md`.

  Returns:
    List of validation error messages (empty when valid).
  """
  name = schemas.SUMMARY_FILENAME
  if not isinstance(raw, Mapping):
    return [f"{name} must hold a JSON object"]
  errors = _format_version_errors(raw, name) + _unknown_key_errors(
      raw, _ALLOWED_SUMMARY_KEYS, name
  )
  judge = raw.get("judge")
  if not isinstance(judge, Mapping):
    errors.append(f"{name}: `judge` must be a JSON object")
  elif "api_key" in judge:
    errors.append(f"{name}: `judge` must not contain `api_key`")
  if "model_vad" in raw:
    errors += _model_vad_errors(raw["model_vad"], name)
  counts = raw.get("counts")
  if not isinstance(counts, Mapping):
    errors.append(f"{name}: `counts` must be a JSON object")
  else:
    errors += _unknown_key_errors(
        counts,
        frozenset((*_SUMMARY_COUNT_KEYS, *_OPTIONAL_SUMMARY_COUNT_KEYS)),
        f"{name}: counts",
    )
    for key in _SUMMARY_COUNT_KEYS:
      if not _is_nonneg_int(counts.get(key)):
        errors.append(f"{name}: counts `{key}` must be a non-negative integer")
    for key in _OPTIONAL_SUMMARY_COUNT_KEYS:
      if key in counts and not _is_nonneg_int(counts[key]):
        errors.append(f"{name}: counts `{key}` must be a non-negative integer")
  for section in ("topline", "metrics"):
    values = raw.get(section)
    if not isinstance(values, Mapping):
      errors.append(f"{name}: `{section}` must be a JSON object")
    else:
      for key, val in values.items():
        if not isinstance(key, str) or not _is_number(val):
          errors.append(f"{name}: {section}[{key!r}] must be a finite number")
  failed = raw.get("failed_tapes")
  if not isinstance(failed, Mapping):
    errors.append(f"{name}: `failed_tapes` must be a JSON object")
  else:
    for tid, reason in failed.items():
      if not _is_text(tid) or not isinstance(reason, str):
        errors.append(
            f"{name}: failed_tapes[{tid!r}] must map a tape_id to a string"
        )
  return errors


def list_rating_ids(ratings_dir: str) -> list[str]:
  """Returns sorted `<tape_id>` stems of `.json` files in `ratings/`."""
  per_tape_dir = os.path.join(ratings_dir, schemas.RATINGS_DIRNAME)
  if not os.path.isdir(per_tape_dir):
    return []
  out: list[str] = []
  for entry in sorted(os.listdir(per_tape_dir)):
    if entry.startswith(".") or entry.endswith(".tmp"):
      continue
    full_path = os.path.join(per_tape_dir, entry)
    if entry.endswith(".json") and os.path.isfile(full_path):
      out.append(entry[: -len(".json")])
  return out


def read_rating(path: str, *, tape_id: str | None = None) -> dict[str, Any]:
  """Reads and validates one `ratings/<tape_id>.json` file.

  Args:
    path: Path to `<tape_id>.json`.
    tape_id: Expected `<tape_id>` stem (inferred from `path` when `None`).

  Returns:
    Validated per-tape rating dictionary.

  Raises:
    OSError: If `path` cannot be opened or read.
    FormatError: If `path` is not valid JSON or fails `rating_errors`.
  """
  expected_id = (
      os.path.basename(path)[: -len(".json")]
      if tape_id is None and path.endswith(".json")
      else tape_id
  )
  try:
    with open(path, "rt", encoding="utf-8") as f:
      raw = json.load(f)
  except (UnicodeDecodeError, json.JSONDecodeError) as e:
    raise FormatError(f"{os.path.basename(path)} is not valid JSON: {e}") from e
  errors = rating_errors(raw, tape_id=expected_id)
  if errors:
    raise FormatError("; ".join(errors))
  return dict(raw)


def _scan_ratings_dir(
    ratings_dir: str, tape_ids: Iterable[str] | None = None
) -> tuple[dict[str, list[str]], list[dict[str, Any]], dict[str, Any] | None]:
  """Scans, validates, and loads `summary.json` and `ratings/<tape_id>.json`."""
  if not os.path.isdir(ratings_dir):
    raise NotADirectoryError(
        f"Ratings path {ratings_dir!r} is not a directory of LiveAV-Bench"
        " ratings."
    )
  report: dict[str, list[str]] = {}
  for entry in sorted(os.listdir(ratings_dir)):
    if entry.startswith(".") or entry.endswith(".tmp"):
      continue
    if entry not in _RATINGS_ROOT_ENTRIES:
      report[entry] = [
          f"unexpected entry {entry!r} (a ratings directory holds only"
          f" {sorted(_RATINGS_ROOT_ENTRIES)})"
      ]

  summary_data: dict[str, Any] | None = None
  summary_path = os.path.join(ratings_dir, schemas.SUMMARY_FILENAME)
  if os.path.lexists(summary_path):
    data, problem = _read_json_object(summary_path)
    if data is None:
      report[schemas.SUMMARY_FILENAME] = [problem]
    else:
      s_errors = summary_errors(data)
      if s_errors:
        report[schemas.SUMMARY_FILENAME] = s_errors
      else:
        summary_data = data

  per_tape_dir = os.path.join(ratings_dir, schemas.RATINGS_DIRNAME)
  if not os.path.isdir(per_tape_dir):
    report[schemas.RATINGS_DIRNAME] = [
        f"missing {schemas.RATINGS_DIRNAME}/ directory"
    ]
    return (
        {key: errors for key, errors in report.items() if errors},
        [],
        summary_data,
    )

  for entry in sorted(os.listdir(per_tape_dir)):
    if entry.startswith(".") or entry.endswith(".tmp"):
      continue
    full_path = os.path.join(per_tape_dir, entry)
    if not entry.endswith(".json") or not os.path.isfile(full_path):
      report[f"{schemas.RATINGS_DIRNAME}/{entry}"] = [
          f"unexpected entry {entry!r} in {schemas.RATINGS_DIRNAME}/"
          " (expected <tape_id>.json)"
      ]

  present_ids = list_rating_ids(ratings_dir)
  present_set = set(present_ids)
  if tape_ids is None:
    if not present_ids:
      report[schemas.RATINGS_DIRNAME] = [
          f"no rating files in {schemas.RATINGS_DIRNAME}/"
      ]
      return (
          {key: errors for key, errors in report.items() if errors},
          [],
          summary_data,
      )
    wanted = present_ids
  else:
    wanted = sorted(set(tape_ids))
    if not wanted:
      report[schemas.RATINGS_DIRNAME] = ["no tape ids specified"]
      return (
          {key: errors for key, errors in report.items() if errors},
          [],
          summary_data,
      )

  loaded: list[dict[str, Any]] = []
  for tid in wanted:
    if tid not in present_set:
      report[tid] = [f"missing {schemas.RATINGS_DIRNAME}/{tid}.json"]
    else:
      path = os.path.join(per_tape_dir, f"{tid}.json")
      data, problem = _read_json_object(path)
      if data is None:
        report[tid] = [problem]
      else:
        r_errors = rating_errors(data, tape_id=tid)
        if r_errors:
          report[tid] = r_errors
        else:
          loaded.append(data)
  return (
      {key: errors for key, errors in report.items() if errors},
      loaded,
      summary_data,
  )


def validate_ratings_dir(
    ratings_dir: str, tape_ids: Iterable[str] | None = None
) -> dict[str, list[str]]:
  """Checks `summary.json` and `ratings/<tape_id>.json` under `ratings_dir`.

  Args:
    ratings_dir: Root directory produced by `rating.run_rating`.
    tape_ids: Optional subset of tape ids that must be present and valid under
      `<ratings_dir>/ratings/`. When `None`, checks every `<tape_id>.json` file
      present and requires at least one rating file.

  Returns:
    Mapping `{entry_or_tape_id: problems}` containing only invalid or missing
    entries (`{}` means valid).

  Raises:
    NotADirectoryError: If `ratings_dir` is not an existing directory.
  """
  problems, _, _ = _scan_ratings_dir(ratings_dir, tape_ids)
  return problems


def load_ratings_dir(
    ratings_dir: str, tape_ids: Iterable[str] | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
  """Validates `ratings_dir` in one pass and returns `(ratings, summary)`."""
  problems, loaded, summary_data = _scan_ratings_dir(ratings_dir, tape_ids)
  raise_if_invalid(problems, f"ratings in {ratings_dir}")
  return loaded, summary_data
