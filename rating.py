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

"""Parallel rollout rating runner, cache management, and offline scoring.

Validates tape and rollout folders before invoking LLM judges, warns when judge
or model voice activity detector (VAD) settings differ from the official
LiveAV-Bench benchmark configuration, rates tapes concurrently with bounded
worker
and judge-RPC semaphores, checkpoints per-tape `ratings/<tape_id>.json` and
`summary.json` atomically, and supports zero-API-call rescoring via
`score_ratings_dir`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
import contextlib
import json
import math
import os
import sys
from typing import Any, TextIO, TypeVar
import urllib.parse

from liveav_bench import dataset
from liveav_bench import rollout_io
from liveav_bench import schemas
from liveav_bench import validation
from liveav_bench.autorater import judge as judge_lib
from liveav_bench.autorater import prompts
from liveav_bench.metrics import scoring
from liveav_bench.metrics import timing
from liveav_bench.metrics import vad as vad_lib

DEFAULT_OFFICIAL_MODEL = judge_lib.DEFAULT_JUDGE_MODEL

_T = TypeVar("_T")


def _redact_url(url: str) -> str:
  """Strips userinfo, query parameters, and fragments from HTTP(S) URLs."""
  try:
    parsed = urllib.parse.urlsplit(url)
  except ValueError:
    return url
  if not parsed.scheme or not parsed.netloc:
    return url
  host = parsed.hostname or ""
  if ":" in host and not host.startswith("["):
    host = f"[{host}]"
  netloc = f"{host}:{parsed.port}" if parsed.port is not None else host
  return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def _sanitize_judge_config(raw: Mapping[str, Any]) -> dict[str, Any]:
  """Returns a copy of `raw` with secrets and URL credentials stripped."""
  out: dict[str, Any] = {}
  for k, v in raw.items():
    key = str(k)
    if key == "api_key":
      continue
    if key == "base_url" and isinstance(v, str):
      out[key] = _redact_url(v)
    else:
      out[key] = v
  return out


def warn_if_unofficial_judge(
    judge_config: Mapping[str, Any], *, stream: TextIO | None = None
) -> bool:
  """Prints warnings if `judge_config` differs from official benchmark defaults.

  Official benchmark comparability requires `judge == "gemini"`,
  `model == DEFAULT_OFFICIAL_MODEL`, and no custom `base_url`.

  Args:
    judge_config: Non-secret judge configuration mapping (such as
      `judge.describe()`).
    stream: Output text stream for warnings (defaults to `sys.stderr`).

  Returns:
    `True` if one or more unofficial-judge warnings were emitted, else `False`.
  """
  target = sys.stderr if stream is None else stream
  warned = False

  judge_name = judge_config.get("judge", "gemini")
  if judge_name != "gemini":
    print(
        f"warning: judge backend {judge_name!r} is not the official 'gemini';"
        " these results are not comparable to official LiveAV-Bench numbers.",
        file=target,
    )
    warned = True

  model = judge_config.get("model")
  if model != DEFAULT_OFFICIAL_MODEL:
    print(
        f"warning: judge model {model!r} is not the official"
        f" {DEFAULT_OFFICIAL_MODEL!r}; these results are not comparable to"
        " official LiveAV-Bench numbers.",
        file=target,
    )
    warned = True

  base_url = judge_config.get("base_url")
  if base_url:
    display_url = (
        _redact_url(base_url) if isinstance(base_url, str) else base_url
    )
    print(
        f"warning: judge requests go to custom endpoint {display_url!r}, which"
        " controls the model serving responses; these results are not"
        " comparable to official LiveAV-Bench numbers.",
        file=target,
    )
    warned = True

  return warned


def _is_official_number(raw: Any, official: float) -> bool:
  """Returns whether `raw` is the finite number `official`."""
  return (
      isinstance(raw, (int, float))
      and not isinstance(raw, bool)
      and math.isfinite(raw)
      and float(raw) == official
  )


def warn_if_unofficial_model_vad(
    vad_config: Mapping[str, Any], *, stream: TextIO | None = None
) -> bool:
  """Prints warnings if `vad_config` differs from official benchmark defaults.

  Official benchmark comparability requires
  `backend == vad_lib.DEFAULT_MODEL_VAD_BACKEND`,
  `floor_dbfs == vad_lib.DEFAULT_MODEL_VAD_FLOOR_DBFS`,
  `threshold == vad_lib.DEFAULT_SILERO_THRESHOLD`, and
  `model_version == vad_lib.OFFICIAL_SILERO_MODEL_VERSION`. A missing field
  counts as differing. `threshold` and `model_version` are only checked for the
  official backend, since another backend is already not comparable.

  Args:
    vad_config: Model VAD configuration mapping (such as
      `model_vad.describe()`).
    stream: Output text stream for warnings (defaults to `sys.stderr`).

  Returns:
    `True` if one or more unofficial-VAD warnings were emitted, else `False`.
  """
  target = sys.stderr if stream is None else stream
  not_comparable = (
      "these results are not comparable to official LiveAV-Bench numbers."
  )
  problems: list[str] = []

  backend = vad_config.get("backend")
  official_backend = backend == vad_lib.DEFAULT_MODEL_VAD_BACKEND
  if not official_backend:
    problems.append(
        f"backend {backend!r} is not the official"
        f" {vad_lib.DEFAULT_MODEL_VAD_BACKEND!r}"
    )

  floor_dbfs = vad_config.get("floor_dbfs")
  if not _is_official_number(floor_dbfs, vad_lib.DEFAULT_MODEL_VAD_FLOOR_DBFS):
    problems.append(
        f"floor {floor_dbfs!r} dBFS is not the official"
        f" {vad_lib.DEFAULT_MODEL_VAD_FLOOR_DBFS!r} dBFS"
    )

  threshold = vad_config.get("threshold")
  if official_backend and not _is_official_number(
      threshold, vad_lib.DEFAULT_SILERO_THRESHOLD
  ):
    problems.append(
        f"threshold {threshold!r} is not the official"
        f" {vad_lib.DEFAULT_SILERO_THRESHOLD!r}"
    )

  model_version = vad_config.get("model_version")
  if (
      official_backend
      and model_version != vad_lib.OFFICIAL_SILERO_MODEL_VERSION
  ):
    problems.append(
        f"weights {model_version!r} are not the official"
        f" {vad_lib.OFFICIAL_SILERO_MODEL_VERSION!r}"
    )

  for problem in problems:
    print(f"warning: model VAD {problem}; {not_comparable}", file=target)
  return bool(problems)


def check_rate_inputs(tapes: Sequence[schemas.Tape], rollouts_dir: str) -> None:
  """Fails fast if `tapes` or `rollouts_dir` cannot be rated cleanly.

  Verifies unique `tape_id`s, validates present rollout folders against
  `FORMATS.md`, and checks that every completed rollout (`output.wav` without
  `error.json`) has a transcript source (`transcript.json`, `output_transcript`
  events in `events.jsonl`, or silent audio). Missing rollout folders and
  `error.json` rollouts are allowed and recorded as `status="failed"` during
  rating.

  Args:
    tapes: Tapes scheduled for rating.
    rollouts_dir: Directory containing `<tape_id>/` rollout folders.

  Raises:
    ValueError: If `tapes` contains duplicate `tape_id`s.
    NotADirectoryError: If `rollouts_dir` is not an existing directory.
    validation.FormatError: If any rollout folder is invalid or any completed
      voiced rollout lacks a transcript source.
  """
  tape_ids = [t.tape_id for t in tapes]
  if len(set(tape_ids)) != len(tape_ids):
    raise ValueError("tapes must have unique tape ids.")

  problems = validation.validate_rollouts_dir(rollouts_dir, tape_ids)
  validation.raise_if_invalid(problems, f"rollout folders in {rollouts_dir}")

  missing_transcripts: dict[str, list[str]] = {}
  for tape_id in tape_ids:
    rollout_dir = os.path.join(rollouts_dir, tape_id)
    if not os.path.isdir(rollout_dir):
      continue
    if os.path.lexists(os.path.join(rollout_dir, schemas.ERROR_FILENAME)):
      continue
    if not rollout_io.has_transcript_source(rollout_dir):
      if rollout_io.is_full_duplex_rollout(rollout_dir):
        missing_transcripts[tape_id] = [
            "completed full-duplex rollout has voiced output.wav without"
            " transcript.json (run `liveav_bench transcribe --backend=gemini`"
            " first)"
        ]
      else:
        missing_transcripts[tape_id] = [
            "completed rollout has voiced output.wav with neither"
            " transcript.json nor output_transcript events (run `liveav_bench"
            " transcribe` first)"
        ]
  validation.raise_if_invalid(
      missing_transcripts, f"untranscribed rollouts in {rollouts_dir}"
  )


def _model_vad_field(vad_desc: Mapping[str, Any] | None) -> dict[str, Any]:
  """Returns the `model_vad` rating or summary entry: none without a VAD."""
  return {} if vad_desc is None else {"model_vad": dict(vad_desc)}


def _failed_rating(
    tape_id: str,
    error: str,
    judge_desc: Mapping[str, Any],
    vad_desc: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Builds an allowlisted `status="failed"` rating dictionary for `tape_id`."""
  return {
      "format_version": schemas.FORMAT_VERSION,
      "tape_id": tape_id,
      "status": "failed",
      "error": error,
      "judge": dict(judge_desc),
      **_model_vad_field(vad_desc),
      "voiced": False,
      "has_input_transcript": False,
      "unprompted_per_min": None,
      "unprompted_sec_per_min": None,
      "timeline": "",
      "user_lines": [],
      "records": [],
  }


def _read_error_reason(error_path: str) -> str:
  """Extracts only the allowlisted `error` message from `error.json`."""
  try:
    raw = dataset.read_json(error_path)
  except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
    return f"Rollout failed (unreadable {schemas.ERROR_FILENAME}: {exc})."
  if isinstance(raw, Mapping) and raw.get("error"):
    return str(raw["error"])
  return "Rollout failed."


def _load_rollout_for_rating(
    tape: schemas.Tape, rollout_dir: str
) -> tuple[rollout_io.RolloutData | None, str]:
  """Checks rollout folder status and loads aligned rollout data on a thread."""
  if not os.path.isdir(rollout_dir):
    return None, f"Missing rollout folder: {rollout_dir}"
  error_path = os.path.join(rollout_dir, schemas.ERROR_FILENAME)
  if os.path.lexists(error_path):
    return None, _read_error_reason(error_path)
  wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
  if not os.path.isfile(wav_path):
    return None, f"Missing {schemas.OUTPUT_AUDIO_FILENAME} in {rollout_dir}"
  if not rollout_io.has_transcript_source(rollout_dir):
    if rollout_io.is_full_duplex_rollout(rollout_dir):
      return None, (
          "Completed full-duplex rollout has voiced output.wav without"
          " transcript.json (run `liveav_bench transcribe --backend=gemini`"
          " first)."
      )
    return None, (
        "Completed rollout has voiced output.wav with neither transcript.json"
        " nor output_transcript events (run `liveav_bench transcribe` first)."
    )
  return rollout_io.load_rollout(tape, rollout_dir, load_audio=True), ""


def _compute_code_signals(
    rollout: rollout_io.RolloutData,
    expectations: Sequence[schemas.Expectation],
    expanded: Sequence[schemas.Expectation],
    model_vad: vad_lib.ModelVad | None,
) -> list[tuple[dict[str, float], dict[str, Any] | None]]:
  """Computes code-timed signals on a thread with `model_vad` scoped to it."""
  voice_activity = (
      contextlib.nullcontext()
      if model_vad is None
      else timing.model_voice_activity(model_vad)
  )
  with voice_activity:
    return [scoring.code_signals(rollout, expectations, e) for e in expanded]


async def _guard_judge_call(
    semaphore: asyncio.Semaphore | None, coro: Awaitable[_T]
) -> _T | None:
  """Awaits `coro` under `semaphore`, returning `None` on `JudgeError`."""
  try:
    if semaphore is None:
      return await coro
    async with semaphore:
      return await coro
  except judge_lib.JudgeError:
    return None


async def rate_tape(
    tape: schemas.Tape,
    rollout_dir: str,
    judge: judge_lib.Judge,
    *,
    judge_semaphore: asyncio.Semaphore | None = None,
    model_vad: vad_lib.ModelVad | None = None,
) -> dict[str, Any]:
  """Rates a single tape's rollout using `judge` and code-timed metrics.

  Missing rollout folders, `error.json` rollouts, and per-tape runtime or I/O
  failures produce allowlisted `status="failed"` rating dictionaries. Per-call
  `judge_lib.JudgeError` failures after bounded retries are isolated on the
  affected expectation record (`judge_error`) while preserving code-timed
  signals and sibling expectations. Fatal `judge_lib.JudgeConfigError`
  exceptions (such as invalid API keys or unknown model names) are re-raised
  immediately so callers can abort the run.

  Args:
    tape: Ground-truth `schemas.Tape` definition.
    rollout_dir: Path to `<rollouts_dir>/<tape.tape_id>/`.
    judge: Concurrent-safe `judge_lib.Judge` instance.
    judge_semaphore: Optional semaphore bounding in-flight judge RPCs across
      expectations and concurrent tapes.
    model_vad: Optional detector of model speech for the waveform-timed signals
      of this tape only (`timing.model_voice_activity`), recorded as `model_vad`
      in the rating. `None` keeps the process-wide
      `timing.set_model_voice_activity` function and records nothing.

  Returns:
    Allowlisted per-tape rating dictionary conforming to `FORMATS.md`.

  Raises:
    judge_lib.JudgeConfigError: If any judge call raises a non-retryable
      configuration, authentication, or model error.
    vad_lib.VadConfigError: If `model_vad` cannot load what it needs.
  """
  judge_desc = _sanitize_judge_config(judge.describe())
  vad_desc: dict[str, Any] | None = None
  if model_vad is not None:
    # Off the event loop: describing an unloaded detector loads its model.
    vad_desc = dict(await asyncio.to_thread(model_vad.describe))
  try:
    rollout, failure_reason = await asyncio.to_thread(
        _load_rollout_for_rating, tape, rollout_dir
    )
  except Exception as exc:  # pylint: disable=broad-exception-caught
    return _failed_rating(
        tape.tape_id, f"{type(exc).__name__}: {exc}", judge_desc, vad_desc
    )
  if rollout is None:
    return _failed_rating(tape.tape_id, failure_reason, judge_desc, vad_desc)

  guidance_units = [
      scoring.build_guidance_unit(rollout, u, tape.facts)
      for u in tape.expectations
      if scoring.is_guidance(u)
  ]
  others = [u for u in tape.expectations if not scoring.is_guidance(u)]
  expanded: list[schemas.Expectation] = []
  owner_ids: list[str] = []
  for u in others:
    children = scoring.expand_events([u])
    expanded.extend(children)
    owner_ids.extend([u.id] * len(children))
  unit_items = prompts.all_unit_items(others)
  # Off the event loop and scoped to this call, so concurrent tapes never block
  # each other or share a detector.
  coded = await asyncio.to_thread(
      _compute_code_signals, rollout, tape.expectations, expanded, model_vad
  )
  timeline = rollout_io.render_timeline(rollout)
  step_timeline = rollout_io.render_timeline(rollout, model_per_step=True)

  behavior_tasks: dict[int, asyncio.Task[str | None]] = {}
  boundary_tasks: dict[tuple[str, str], asyncio.Task[dict[str, Any] | None]] = (
      {}
  )
  unit_tasks: dict[int, asyncio.Task[dict[str, Any] | None]] = {}
  content_tasks: dict[int, asyncio.Task[dict[str, Any] | None]] = {}
  unit_of: dict[str, tuple[int, str]] = {}
  all_tasks: list[asyncio.Task[Any]] = []

  try:
    behavior_specs: list[tuple[int, dict[str, Any]]] = []
    for i, (_, payload) in enumerate(coded):
      if payload is not None:
        behavior_specs.append((i, payload))

    boundary_specs: list[tuple[tuple[str, str], str]] = []
    for g in guidance_units:
      for boundary in g.boundaries:
        g_prompt = scoring.build_guidance_prompt(
            rollout, g, boundary, tape.facts
        )
        boundary_specs.append(((g.expectation.id, boundary.id), g_prompt))

    unit_specs: list[tuple[int, str, tuple[str, ...]]] = []
    for u_idx, u in enumerate(others):
      u_kind = scoring.unit_kind(u)
      if u.events and u_kind is not None:
        subtype = u.labels.get("subtype", "")
        for ev in u.events:
          unit_of[f"{u.id}/{ev.id}"] = (u_idx, subtype)
        u_prompt = scoring.build_unit_prompt(
            u, step_timeline=step_timeline, rollout=rollout
        )
        unit_specs.append((u_idx, u_prompt, u_kind.flags))

    content_specs: list[tuple[int, str]] = []
    for i, (e, (sig, _)) in enumerate(zip(expanded, coded, strict=True)):
      if prompts.judge_kind(e) is not None:
        tl = (
            step_timeline
            if scoring.uses_step_timeline(rollout, e)
            else timeline
        )
        c_prompt = scoring.build_content_prompt(
            e,
            timeline=tl,
            sig=sig,
            rollout=rollout,
            expectations=tape.expectations,
            unit_items=unit_items.get(e.id, ""),
        )
        content_specs.append((i, c_prompt))

    for i, payload in behavior_specs:
      task = asyncio.create_task(
          _guard_judge_call(judge_semaphore, judge.rate_behavior(payload))
      )
      behavior_tasks[i] = task
      all_tasks.append(task)
    for key, g_prompt in boundary_specs:
      task = asyncio.create_task(
          _guard_judge_call(judge_semaphore, judge.rate_guidance(g_prompt))
      )
      boundary_tasks[key] = task
      all_tasks.append(task)
    for u_idx, u_prompt, flags in unit_specs:
      task = asyncio.create_task(
          _guard_judge_call(judge_semaphore, judge.rate_unit(u_prompt, flags))
      )
      unit_tasks[u_idx] = task
      all_tasks.append(task)
    for i, c_prompt in content_specs:
      task = asyncio.create_task(
          _guard_judge_call(judge_semaphore, judge.rate_content(c_prompt))
      )
      content_tasks[i] = task
      all_tasks.append(task)

    if all_tasks:
      await asyncio.gather(*all_tasks)
  except BaseException as exc:
    for task in all_tasks:
      if not task.done():
        task.cancel()
    if all_tasks:
      await asyncio.gather(*all_tasks, return_exceptions=True)
    if isinstance(exc, Exception) and not isinstance(
        exc, judge_lib.JudgeConfigError
    ):
      return _failed_rating(
          tape.tape_id, f"{type(exc).__name__}: {exc}", judge_desc, vad_desc
      )
    raise

  by_unit: dict[str, list[dict[str, Any]]] = {}
  for g in guidance_units:
    boundary_verdicts = {
        boundary.id: boundary_tasks[(g.expectation.id, boundary.id)].result()
        for boundary in g.boundaries
    }
    by_unit[g.expectation.id] = scoring.build_guidance_records(
        rollout, g, boundary_verdicts
    )
  for i, (e, owner_id, (base_sig, _)) in enumerate(
      zip(expanded, owner_ids, coded, strict=True)
  ):
    judge_err: str | None = None
    fdb_tag: str | None = None
    if i in behavior_tasks:
      fdb_tag = behavior_tasks[i].result()
      if fdb_tag is None:
        judge_err = "behavior"
    unit_verdict: dict[str, Any] | None = None
    if e.id in unit_of:
      u_idx, subtype = unit_of[e.id]
      unit_verdict = unit_tasks[u_idx].result()
      if unit_verdict is None:
        judge_err = f"{subtype}_unit"
    content_verdict: dict[str, Any] | None = None
    if i in content_tasks:
      content_verdict = content_tasks[i].result()
      if content_verdict is None:
        judge_err = "content"
    by_unit.setdefault(owner_id, []).append(
        scoring.build_record(
            e,
            base_sig,
            rollout,
            fdb_tag=fdb_tag,
            unit_verdict=unit_verdict,
            content_verdict=content_verdict,
            judge_error=judge_err,
        )
    )
  records: list[dict[str, Any]] = []
  for u in tape.expectations:
    records.extend(by_unit.pop(u.id, ()))

  raw_unprompted = timing.unprompted_per_min(rollout, tape.expectations)
  unprompted = float(raw_unprompted) if math.isfinite(raw_unprompted) else None
  raw_unprompted_sec = timing.unprompted_sec_per_min(rollout, tape.expectations)
  unprompted_sec = (
      float(raw_unprompted_sec) if math.isfinite(raw_unprompted_sec) else None
  )
  return {
      "format_version": schemas.FORMAT_VERSION,
      "tape_id": tape.tape_id,
      "status": "completed",
      "error": "",
      "judge": judge_desc,
      **_model_vad_field(vad_desc),
      "voiced": rollout.model_audio is not None,
      "has_input_transcript": rollout.has_input_transcript,
      "unprompted_per_min": unprompted,
      "unprompted_sec_per_min": unprompted_sec,
      "timeline": timeline,
      "user_lines": scoring.user_lines(rollout, tape.expectations),
      "records": records,
  }


def _load_cached_rating(
    path: str,
    tape_id: str,
    expected_judge: Mapping[str, Any],
    expected_model_vad: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
  """Returns cached rating dict at `path` if valid, error-free, and matching.

  Args:
    path: Path to `<tape_id>.json`.
    tape_id: Expected tape id of the rating.
    expected_judge: `judge` metadata the rating must have been made with.
    expected_model_vad: `model_vad` metadata the rating must have been made
      with; `None` matches only ratings saved without `model_vad`.
  """
  if not os.path.isfile(path):
    return None
  try:
    cached = validation.read_rating(path, tape_id=tape_id)
  except (OSError, validation.FormatError):
    return None
  if cached.get("status") != "completed":
    return None
  if cached.get("judge") != expected_judge:
    return None
  if cached.get("model_vad") != expected_model_vad:
    return None
  if any("judge_error" in r for r in cached.get("records", ())):
    return None
  return cached


async def run_rating(
    tapes: Sequence[schemas.Tape],
    rollouts_dir: str,
    output_dir: str,
    judge: judge_lib.Judge,
    *,
    num_workers: int = 1,
    max_judge_concurrency: int = 16,
    skip_existing: bool = False,
    on_done: Callable[[dict[str, Any]], None] | None = None,
    model_vad: vad_lib.ModelVad | None = None,
) -> dict[str, Any]:
  """Rates `tapes` against `rollouts_dir` and writes ratings into `output_dir`.

  Validates inputs (`check_rate_inputs`) and runs `judge.preflight()` and
  `model_vad.preflight()` on a worker thread before creating output files.
  Writes `<output_dir>/ratings/<tape_id>.json` and
  `<output_dir>/summary.json` atomically via `dataset.write_json_atomic`.

  Args:
    tapes: Ordered sequence of unique `schemas.Tape` objects to evaluate.
    rollouts_dir: Directory containing `<tape_id>/` rollout folders.
    output_dir: Destination directory receiving `ratings/<tape_id>.json` and
      `summary.json`.
    judge: Concurrent-safe `judge_lib.Judge` instance.
    num_workers: Maximum number of tapes evaluated concurrently (`>= 1`).
    max_judge_concurrency: Maximum in-flight judge RPCs across all tapes (`>=
      1`).
    skip_existing: When `True`, reuse existing `<tape_id>.json` files that pass
      `validation.read_rating`, have `status == "completed"`, contain no
      `judge_error` records, and match `judge.describe()` and
      `model_vad.describe()` (without `model_vad`, only files saved without
      `model_vad` metadata).
    on_done: Optional callback invoked with each tape's rating dictionary as it
      completes.
    model_vad: Optional detector of model speech for waveform-timed signals (see
      `rate_tape`), recorded as `model_vad` in every rating and in
      `summary.json`.

  Returns:
    The `summary.json` dictionary written to `<output_dir>/summary.json`.

  Raises:
    ValueError: If `num_workers < 1`, `max_judge_concurrency < 1`, or `tapes`
      has duplicate `tape_id`s.
    NotADirectoryError: If `rollouts_dir` is not an existing directory.
    validation.FormatError: If any rollout folder fails validation or any
      completed voiced rollout lacks a transcript source.
    judge_lib.JudgeConfigError: If `judge.preflight()` or any judge call fails
      with a non-retryable configuration, auth, or model error.
    vad_lib.VadConfigError: If `model_vad.preflight()` fails.
  """
  if num_workers < 1:
    raise ValueError(f"num_workers must be at least 1, got {num_workers}.")
  if max_judge_concurrency < 1:
    raise ValueError(
        "max_judge_concurrency must be at least 1,"
        f" got {max_judge_concurrency}."
    )

  await asyncio.to_thread(check_rate_inputs, tapes, rollouts_dir)
  await asyncio.to_thread(judge.preflight)
  vad_desc: dict[str, Any] | None = None
  if model_vad is not None:
    await asyncio.to_thread(model_vad.preflight)
    vad_desc = dict(model_vad.describe())

  judge_desc = _sanitize_judge_config(judge.describe())
  per_tape_dir = os.path.join(output_dir, schemas.RATINGS_DIRNAME)
  await asyncio.to_thread(os.makedirs, per_tape_dir, exist_ok=True)

  worker_semaphore = asyncio.Semaphore(num_workers)
  judge_semaphore = asyncio.Semaphore(max_judge_concurrency)
  aborted = False

  async def _rate_one(tape: schemas.Tape) -> dict[str, Any]:
    nonlocal aborted
    rollout_dir = os.path.join(rollouts_dir, tape.tape_id)
    rating_path = os.path.join(per_tape_dir, f"{tape.tape_id}.json")
    if skip_existing:
      cached = await asyncio.to_thread(
          _load_cached_rating, rating_path, tape.tape_id, judge_desc, vad_desc
      )
      if cached is not None:
        if on_done is not None:
          on_done(dict(cached))
        return cached

    async with worker_semaphore:
      if aborted:
        raise asyncio.CancelledError()
      try:
        result = await rate_tape(
            tape,
            rollout_dir,
            judge,
            judge_semaphore=judge_semaphore,
            model_vad=model_vad,
        )
      except judge_lib.JudgeConfigError:
        aborted = True
        raise
      except Exception as exc:  # pylint: disable=broad-exception-caught
        result = _failed_rating(
            tape.tape_id, f"{type(exc).__name__}: {exc}", judge_desc, vad_desc
        )
      await asyncio.to_thread(dataset.write_json_atomic, rating_path, result)
    if on_done is not None:
      on_done(dict(result))
    return result

  tasks = [asyncio.create_task(_rate_one(t)) for t in tapes]
  try:
    tape_ratings = list(await asyncio.gather(*tasks))
  except BaseException:
    aborted = True
    for task in tasks:
      if not task.done():
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    raise

  summary = {
      "format_version": schemas.FORMAT_VERSION,
      "judge": judge_desc,
      **_model_vad_field(vad_desc),
      **scoring.summarize(tape_ratings),
  }
  summary_path = os.path.join(output_dir, schemas.SUMMARY_FILENAME)
  await asyncio.to_thread(dataset.write_json_atomic, summary_path, summary)
  return summary


def _shared_metadata(
    key: str, ratings: Sequence[Mapping[str, Any]]
) -> Mapping[str, Any] | None:
  """Returns the common setting or rejects a misleading single summary."""
  first = ratings[0]
  value = first.get(key)
  for other in ratings[1:]:
    if other.get(key) != value:
      raise validation.FormatError(
          f"Ratings for {first['tape_id']!r} and {other['tape_id']!r} have"
          f" different {key} settings. Select tapes with matching settings."
      )
  return value


def score_ratings_dir(
    ratings_dir: str, tape_ids: Iterable[str] | None = None
) -> dict[str, Any]:
  """Recomputes `summary.json` offline from saved per-tape rating files.

  Validates the ratings directory and makes no LLM API calls. Takes `judge`
  and optional `model_vad` settings from the selected completed ratings, or
  from all selected ratings if none completed.

  Args:
    ratings_dir: Directory produced by `run_rating`.
    tape_ids: Optional subset of tape ids to include in the recomputed summary.
      Defaults to all rated tapes in `<ratings_dir>/ratings/`.

  Returns:
    Recomputed summary dictionary conforming to `FORMATS.md`.

  Raises:
    NotADirectoryError: If `ratings_dir` is not an existing directory.
    validation.FormatError: If `ratings_dir` or any selected rating file is
      missing or invalid, or the settings for the summary disagree.
  """
  tape_ratings, _ = validation.load_ratings_dir(ratings_dir, tape_ids)
  # summary.json describes the last run, which may cover different tapes.
  # Failed tapes contribute no scores. Keep their metadata if all failed.
  completed = [r for r in tape_ratings if r["status"] == "completed"]
  sources = completed or tape_ratings
  judge_meta = _shared_metadata("judge", sources)
  vad_meta = _shared_metadata("model_vad", sources)

  return {
      "format_version": schemas.FORMAT_VERSION,
      "judge": _sanitize_judge_config(judge_meta or {}),
      **_model_vad_field(vad_meta),
      **scoring.summarize(tape_ratings),
  }
