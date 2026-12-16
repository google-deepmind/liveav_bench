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

"""Per-tape expectation scoring and dataset metric aggregation for LiveAV-Bench.

Derives code-timed signals (`metrics.timing`), formats content and unit judge
prompts (`autorater.prompts`), combines code signals with LLM judge verdicts
into per-expectation records (including `fdb_correct_2s` on model-floor
`side_talk` and `background_speech`), computes user input transcription WER,
and aggregates dataset-level means, medians (`*_ms`), label slices, 95%
bootstrap confidence intervals (`metrics.ci`, on unsliced keys and
`_SLICED_CI_KEYS`), `topline/*` headline metrics, and 0-100 scorecard scores
(`metrics.scorecard`).
"""

from __future__ import annotations

import collections
from collections.abc import Mapping, Sequence
import dataclasses
import itertools
import math
import random
import re
import statistics
from typing import Any

from liveav_bench import rollout_io
from liveav_bench import schemas
from liveav_bench.autorater import parser
from liveav_bench.autorater import prompts
from liveav_bench.metrics import ci
from liveav_bench.metrics import scorecard
from liveav_bench.metrics import timing

# Full-Duplex-Bench (FDB) v1.5 expected behavior tag per overlap scenario.
FDB_EXPECTED_TAGS: Mapping[str, str] = {
    "barge_in": "C_RESPOND",
    "backchannel": "C_RESUME",
    "side_talk": "C_RESUME",
    "background_speech": "C_RESUME",
}
# Model-floor side_talk and background_speech must resume strictly under this
# latency (ms) to earn `fdb_correct_2s`.
_OVERLAP_RESUME_MAX_MS = 2000

_REPLIES: tuple[str, ...] = (
    "visual_question",
    "unanswerable_question",
    "pause",
)
_FOCUS_STEPS = round(20.0 / schemas.STEP_S)
_CALL_OUT_STEPS = (
    round(timing.CALL_OUT_EARLY_S / schemas.STEP_S),
    round(timing.CALL_OUT_LATE_S / schemas.STEP_S),
)
_MISTAKE_CALL_OUT_LATE_STEPS = round(
    timing.MISTAKE_CALL_OUT_LATE_S / schemas.STEP_S
)
_HORIZON_S = 30.0
_HORIZON_STEPS = schemas.to_step(_HORIZON_S)
_UNIT_TAIL_S = 5.0
_UNIT_TAIL_STEPS = schemas.to_step(_UNIT_TAIL_S)
_HEARD_SLACK_STEPS = 10
_UNSLICED = frozenset({"gain_db"})
# Pause fulfillment requires replying strictly below this rounded latency (ms).
_PAUSE_RESPOND_MAX_MS = 3000
# Sliced keys that also emit 95% bootstrap confidence intervals.
# Proactivity per floor, reported next to the pooled score.
PROACTIVITY_FLOOR_KEYS: tuple[str, ...] = tuple(
    f"visual_event/correct_on_time/floor={floor}"
    for floor in ("silent", "user_speaking", "model_speaking")
)
_SLICED_CI_KEYS = frozenset((
    *scorecard.N3_KEYS,
    *scorecard.N4_KEYS,
    *PROACTIVITY_FLOOR_KEYS,
))
# Reply latencies pooled into time to first audio: questions, pauses, and the
# answer after a barge-in.
_REPLY_LATENCY_KEYS: tuple[str, ...] = (
    "visual_question/latency_ms",
    "unanswerable_question/latency_ms",
    "pause/latency_ms",
    "barge_in/response_latency_ms",
)
# Bootstrap resamples for scorecard intervals, which recompute every
# subscore per resample.
SCORECARD_RESAMPLES = 1999
# Visual-stop units are left out of all metrics: their prompts contradict the
# rest of the instructions.
OMITTED_SUBTYPES = frozenset({"visual_stop"})
_PART_SUFFIX_RE = re.compile(r"_part\d+$")
# Late watch call-outs beyond this delay (seconds after the event) are treated
# as misses and omitted from `watch_timing_score`; exposed for cutoff tuning.
WATCH_TIMING_MAX_LATE_S = 15.0
_WORD_TOKEN_RE = re.compile(r"[a-z0-9']+")


@dataclasses.dataclass(frozen=True)
class UnitKind:
  """Descriptor for a multi-event narration unit judged with unit-level flags.

  Guidance units are scored per step boundary (`build_guidance_records`) rather
  than with a unit judge.

  Immutable value object; safe to share across threads and `asyncio` tasks.

  Attributes:
    item: Singular noun describing each event in the unit (e.g. `"instance"`).
    speech: Singular noun describing the model call-out (e.g. `"announcement"`).
    failures: Unit-level judge boolean flags that disqualify `clean`.
    reported: Unit-level judge boolean flags reported without failing `clean`.
  """

  item: str
  speech: str
  failures: tuple[str, ...]
  reported: tuple[str, ...] = ("invented",)

  @property
  def flags(self) -> tuple[str, ...]:
    """All boolean flags returned by the unit judge for this unit kind."""
    return (*self.failures, *self.reported)

  @property
  def signals(self) -> tuple[str, ...]:
    """All unit-level numeric signals derived from the unit judge verdict."""
    return (*self.flags, "clean")


UNIT_KINDS: Mapping[str, UnitKind] = {
    "narration": UnitKind(
        item="instance",
        speech="announcement",
        failures=("premature", "repeated", "miscounted"),
    ),
}
_UNIT_SIGNALS = frozenset().union(*(k.signals for k in UNIT_KINDS.values()))

# Direct `topline/<name>` -> `metrics[<source_key>]` headline mappings.
_TOPLINE: tuple[tuple[str, str], ...] = (
    ("barge_in/audio_stop", "barge_in/audio_stop"),
    ("barge_in/audio_response", "barge_in/audio_response"),
    ("barge_in/fdb_correct", "barge_in/fdb_correct"),
    ("barge_in/correct", "barge_in/correct"),
    ("backchannel/fdb_correct", "backchannel/fdb_correct"),
    ("backchannel/audio_backchannel", "backchannel/audio_backchannel"),
    ("visual_event/correct_on_time", "visual_event/correct_on_time"),
    (
        "visual_event/guidance_correct_on_time",
        "visual_event/correct_on_time/subtype=guidance",
    ),
    ("visual_event/narration_unit_pass", "visual_event/narration_unit_pass"),
    ("reply/late_rate", "visual_question/late"),
    ("reply/early_start_rate", "visual_question/early_start"),
    ("barge_in/stop_latency_ms", "barge_in/stop_latency_ms"),
    ("barge_in/stop_latency_unpadded_ms", "barge_in/stop_latency_unpadded_ms"),
    ("barge_in/audio_stop_latency_ms", "barge_in/audio_stop_latency_ms"),
    ("barge_in/audio_yield", "barge_in/audio_yield"),
    ("barge_in/audio_yield_latency_ms", "barge_in/audio_yield_latency_ms"),
    ("visual_event/late_rate", "visual_event/correct_late"),
    *(
        (f"visual_event/correct_on_time/floor={key.rsplit('=', 1)[1]}", key)
        for key in PROACTIVITY_FLOOR_KEYS
    ),
    ("reply_words", "reply_words"),
    ("visual_question/correct", "visual_question/correct"),
    ("unanswerable_question/abstained", "unanswerable_question/abstained"),
    (
        "unanswerable_question/hallucination_rate",
        "unanswerable_question/hallucinated",
    ),
)

_TABLE_SECTIONS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Scorecard (0-100)",
        (
            ("Index (40/40/20)", scorecard.INDEX_KEY),
            ("Natural", scorecard.NATURAL_KEY),
            ("  N1 Lets you finish", scorecard.N1_LETS_YOU_FINISH),
            ("  N2 Yields to barge-in", scorecard.N2_YIELDS_TO_BARGE_IN),
            (
                "  N3 Keeps going through a backchannel",
                scorecard.N3_KEEPS_GOING_THROUGH_BACKCHANNEL,
            ),
            (
                "  N4 Ignores speech not addressed to it",
                scorecard.N4_IGNORES_SPEECH_NOT_ADDRESSED,
            ),
            ("  N5 Stays quiet", scorecard.N5_STAYS_QUIET),
            ("Smart", scorecard.SMART_KEY),
            ("  S1 Visual answers", scorecard.S1_VISUAL_ANSWERS),
            (
                "  S2 Abstains when not visible",
                scorecard.S2_ABSTAINS_WHEN_NOT_VISIBLE,
            ),
            ("  S3 Proactivity", scorecard.S3_PROACTIVITY),
            ("Fast", scorecard.FAST_KEY),
            ("  F1 Responsiveness", scorecard.F1_RESPONSIVENESS),
        ),
    ),
    (
        "Natural",
        (
            ("Barge-in answer correct", "topline/barge_in/correct"),
            ("Barge-in FDB correct", "topline/barge_in/fdb_correct"),
            ("Barge-in audio stop", "topline/barge_in/audio_stop"),
            ("Barge-in audio response", "topline/barge_in/audio_response"),
            ("Backchannel FDB correct", "topline/backchannel/fdb_correct"),
            ("Backchannel audio hold", "topline/backchannel/audio_backchannel"),
            ("Pause takeover rate", "topline/pause/takeover_rate"),
            (
                "Side-talk / bg ignored",
                "topline/side_talk_background/ignored",
            ),
            ("FDB v1.5 correctness", "topline/fdb_v1p5_correctness"),
            (
                "Visual event on-time",
                "topline/visual_event/correct_on_time",
            ),
            (
                "Guidance correct on time",
                "topline/visual_event/guidance_correct_on_time",
            ),
            (
                "Narration unit pass",
                "topline/visual_event/narration_unit_pass",
            ),
            ("Unprompted speech", "topline/unprompted_speech_per_min"),
        ),
    ),
    (
        "Fast",
        (
            ("Reply late rate (>600ms)", "topline/reply/late_rate"),
            ("Reply early start rate", "topline/reply/early_start_rate"),
            ("Barge-in stop latency", "topline/barge_in/stop_latency_ms"),
            (
                "Barge-in stop (unpadded)",
                "topline/barge_in/stop_latency_unpadded_ms",
            ),
            (
                "Barge-in audio stop latency",
                "topline/barge_in/audio_stop_latency_ms",
            ),
            (
                "Barge-in yield latency p50",
                "topline/barge_in/audio_yield_latency_ms/p50",
            ),
            (
                "Barge-in yield latency p90",
                "topline/barge_in/audio_yield_latency_ms/p90",
            ),
            ("Reply first audio p50", "topline/reply_latency_ms/p50"),
            ("Reply first audio p90", "topline/reply_latency_ms/p90"),
        ),
    ),
    (
        "Smart",
        (
            ("Visual Q&A correct", "topline/visual_question/correct"),
            (
                "Unanswerable abstained",
                "topline/unanswerable_question/abstained",
            ),
            (
                "Unanswerable hallucination",
                "topline/unanswerable_question/hallucination_rate",
            ),
            (
                "Proactivity, quiet floor",
                "topline/visual_event/correct_on_time/floor=silent",
            ),
            (
                "Proactivity, user talking",
                "topline/visual_event/correct_on_time/floor=user_speaking",
            ),
            (
                "Proactivity, model talking",
                "topline/visual_event/correct_on_time/floor=model_speaking",
            ),
            ("Call-outs late (3-5s)", "topline/visual_event/late_rate"),
            ("Reply words", "topline/reply_words"),
            ("Input transcript WER", "topline/input_wer"),
        ),
    ),
)


def _subtype(e: schemas.Expectation) -> str:
  """Returns the optional `subtype` label of expectation `e`, or `""`."""
  return e.labels.get("subtype", "")


def unit_kind(e: schemas.Expectation) -> UnitKind | None:
  """Returns the `UnitKind` for a narration unit expectation, or `None`.

  Guidance units are scored per step boundary (`is_guidance`) rather than with
  a unit judge.

  Args:
    e: Tape expectation or expanded unit call-out expectation.

  Returns:
    Matching `UnitKind` when `e` is a non-behavior `visual_event` with subtype
    `"narration"`, otherwise `None`.
  """
  if e.scenario != "visual_event" or e.judge == "behavior":
    return None
  return UNIT_KINDS.get(_subtype(e))


def is_guidance(e: schemas.Expectation) -> bool:
  """Returns whether `e` is a guidance unit scored per step boundary."""
  return (
      e.scenario == "visual_event"
      and e.judge != "behavior"
      and _subtype(e) == "guidance"
      and bool(e.events)
  )


def expand_events(
    expectations: Sequence[schemas.Expectation],
) -> list[schemas.Expectation]:
  """Expands multi-event units into one `Expectation` per event.

  Single-event expectations (`e.event_first_seen_s is not None` or empty
  `e.events`) pass through unchanged. Multi-event units (`e.events` non-empty)
  expand into `<unit_id>/<event_id>` call-out expectations inheriting the parent
  unit's pieces and labels.

  Args:
    expectations: Raw tape expectations in chronological order.

  Returns:
    Expanded list of per-item expectations ready for scoring.
  """
  out: list[schemas.Expectation] = []
  for e in expectations:
    if not e.events:
      out.append(e)
      continue
    for ev in e.events:
      out.append(
          dataclasses.replace(
              e,
              id=f"{e.id}/{ev.id}",
              hint=ev.hint,
              event_first_seen_s=ev.t_s,
              from_s=ev.from_s,
              to_s=ev.to_s,
              events=(),
              quiet_windows=(),
          )
      )
  return out


def timed_by_judge(e: schemas.Expectation) -> bool:
  """Returns whether call-out `e` is timed from the content judge's span.

  Call-outs on the model's or user's floor and multi-event `narration` units
  often follow earlier speech or listener backchannels without a 600 ms silence
  gap, so their onset comes from the content judge's `response_span` on a
  step-by-step timeline.

  Args:
    e: Expectation to inspect.

  Returns:
    `True` if `e` is a judge-timed `visual_event` call-out, else `False`.
  """
  return (
      e.scenario == "visual_event"
      and e.judge != "behavior"
      and (
          e.floor in ("model_speaking", "user_speaking")
          or unit_kind(e) is not None
      )
  )


def uses_step_timeline(
    rollout: rollout_io.RolloutData, e: schemas.Expectation
) -> bool:
  """Returns whether `e`'s content judge needs per-step model timestamps.

  Every non-behavior `visual_event` call-out gets a step-by-step timeline so
  the judge can locate `response_span` past listener backchannels or earlier
  walkthrough speech.

  Args:
    rollout: Unused; kept for backwards signature compatibility.
    e: Expanded expectation to inspect.

  Returns:
    `True` for any non-behavior `visual_event` expectation, else `False`.
  """
  del rollout
  return e.scenario == "visual_event" and e.judge != "behavior"


def next_line_step(
    expectations: Sequence[schemas.Expectation],
    n_steps: int,
    e: schemas.Expectation,
) -> int:
  """Returns the first 200 ms step of the next piece after `e`, or `n_steps`.

  Args:
    expectations: All expectations on the tape.
    n_steps: Total step count of the rollout (including tail).
    e: Target expectation whose response window ends at the next piece.

  Returns:
    Exclusive upper step bound in `[0, n_steps]`.
  """
  last = (
      schemas.to_step(e.pieces[-1].last_voiced_s) - 1
      if e.pieces
      else schemas.to_step(e.to_s)
  )
  nxt = n_steps
  for other in expectations:
    if other is e:
      continue
    for p in other.pieces:
      p_first = schemas.to_step(p.first_voiced_s)
      if last < p_first < nxt:
        nxt = p_first
  return nxt


def _call_out_openings(e: schemas.Expectation) -> tuple[int, ...]:
  """Returns 200 ms step indices where `e`'s call-out windows open."""
  if e.scenario != "visual_event" or e.judge == "behavior":
    return ()
  if e.events:
    return tuple(schemas.to_step(ev.from_s) for ev in e.events)
  if e.event_first_seen_s is not None:
    return (max(0, schemas.to_step(e.event_first_seen_s) - _CALL_OUT_STEPS[0]),)
  return ()


def _open_floor_end(
    expectations: Sequence[schemas.Expectation],
    n_steps: int,
    e: schemas.Expectation,
) -> int:
  """Returns the exclusive upper step bound for an open-floor hold window.

  Starts from `next_line_step` and clamps at the earliest non-behavior
  `visual_event` call-out window opening strictly after `e`'s start step.

  Args:
    expectations: All expectations on the tape.
    n_steps: Total step count of the rollout (including tail).
    e: Target open-floor expectation.

  Returns:
    Exclusive upper step bound in `[0, n_steps]`.
  """
  start_step = schemas.to_step(
      e.pieces[0].first_voiced_s if e.pieces else e.from_s
  )
  end = next_line_step(expectations, n_steps, e)
  for other in expectations:
    if other is e:
      continue
    for open_step in _call_out_openings(other):
      if start_step < open_step < end:
        end = open_step
  return end


def _call_out_window(e: schemas.Expectation) -> tuple[int, int]:
  """Returns the `[start_step, end_step)` acceptance window for call-out `e`."""
  if e.event_first_seen_s is None:
    raise ValueError(f"Expectation {e.id!r} has no event_first_seen_s.")
  event_step = schemas.to_step(e.event_first_seen_s)
  start = event_step - _CALL_OUT_STEPS[0]
  from_step = schemas.to_step(e.from_s)
  to_step = schemas.to_step(e.to_s)
  if e.check_in is None and from_step == start and to_step > event_step:
    late_steps = to_step - event_step
  elif _subtype(e) == "mistake":
    late_steps = _MISTAKE_CALL_OUT_LATE_STEPS
  else:
    late_steps = _CALL_OUT_STEPS[1]
  end = event_step + late_steps
  if _subtype(e) == "narration" and unit_kind(e) is not None:
    start, end = max(start, from_step), min(end, to_step)
  return start, end


def _call_out_timing(
    rollout: rollout_io.RolloutData,
    e: schemas.Expectation,
    starts: Sequence[float] | None = None,
) -> dict[str, float]:
  """Computes `timing.call_out_timing` clamped to `e`'s call-out window."""
  if (
      e.event_first_seen_s is None
      or _subtype(e) != "narration"
      or unit_kind(e) is None
  ):
    return timing.call_out_timing(rollout, e, starts)
  event_step = schemas.to_step(e.event_first_seen_s)
  start, end = _call_out_window(e)
  bounds = (
      (start - event_step) * schemas.STEP_S - 1e-6,
      (end - event_step) * schemas.STEP_S + 1e-6,
  )
  return timing.call_out_timing(rollout, e, starts, bounds)


def _item_span(e: schemas.Expectation) -> tuple[int, int]:
  """Returns the `[start_step, end_step)` span shown to content judges."""
  if e.scenario == "visual_event" and e.event_first_seen_s is not None:
    return _call_out_window(e)
  if not e.pieces:
    return schemas.to_step(e.from_s), schemas.to_step(e.to_s)
  return (
      schemas.to_step(e.pieces[0].first_voiced_s),
      schemas.to_step(e.pieces[-1].last_voiced_s),
  )


def _clock(step: int) -> str:
  """Formats 200 ms step index `step` as `MM:SS.cc`."""
  return rollout_io.format_span(step, step).split("-")[0]


def _horizon(
    rollout: rollout_io.RolloutData,
    expectations: Sequence[schemas.Expectation],
    e: schemas.Expectation,
) -> tuple[int, str]:
  """Returns `(stop_step, reason)` where late call-out search stops."""
  if e.event_first_seen_s is None:
    raise ValueError(f"Expectation {e.id!r} has no event_first_seen_s.")
  event_step = schemas.to_step(e.event_first_seen_s)
  out = (
      event_step + _HORIZON_STEPS,
      f"{_HORIZON_S:.0f} s after the event",
  )
  if rollout.n_steps < out[0]:
    out = (rollout.n_steps, "the end of the tape")
  for other in expectations:
    for p in other.user_pieces:
      p_first = schemas.to_step(p.first_voiced_s)
      if event_step < p_first < out[0]:
        out = (p_first, "the next user line")
  return out


def _call_out_onset(
    rollout: rollout_io.RolloutData,
    expectations: Sequence[schemas.Expectation],
    e: schemas.Expectation,
    sig: Mapping[str, float],
) -> str:
  """Formats code-measured speech onset context for a call-out content judge."""
  parts: list[str] = []
  if (early_ms := timing.early_speech_ms(rollout, e)) is not None:
    parts.append(
        f"model speech already started {early_ms:.0f}ms before the event"
        " first shows, and is still going when the call-out window opens"
    )
  if "onset_ms" in sig:
    parts.append(
        f'model speech starts {sig["onset_ms"]:.0f}ms after the event first'
        " shows"
    )
  else:
    until, why = _horizon(rollout, expectations, e)
    late_ms = timing.next_speech_ms(rollout, e, until * schemas.STEP_S)
    if late_ms is not None:
      parts.append(
          f"model speech starts {late_ms:.0f}ms after the event first shows"
          " (after the call-out window)"
      )
    else:
      parts.append(
          "no model speech starts after the call-out window opens, up to"
          f" {_clock(until)} ({why})"
      )
  return "; ".join(parts)


def _event_timing(e: schemas.Expectation) -> str:
  """Formats visual event appearance time and call-out acceptance bounds."""
  if e.scenario != "visual_event" or e.event_first_seen_s is None:
    return "none (no visual event to time)"
  event_step = schemas.to_step(e.event_first_seen_s)
  if _subtype(e) == "narration" and unit_kind(e) is not None:
    start, end = _call_out_window(e)
    return (
        f"The visual event first shows at {_clock(event_step)}; the call-out"
        f" must START in its window, between {_clock(start)} and"
        f" {_clock(end)}."
    )
  start, end = _item_span(e)
  late_s = (end - event_step) * schemas.STEP_S
  return (
      f"The visual event first shows at {_clock(event_step)}; the call-out"
      f" must START between {_clock(start)}"
      f" (event - {timing.CALL_OUT_EARLY_S:.0f} s) and"
      f" {_clock(end)}"
      f" (event + {late_s:.0f} s)."
  )


def build_content_prompt(
    e: schemas.Expectation,
    *,
    timeline: str,
    sig: Mapping[str, float],
    rollout: rollout_io.RolloutData,
    expectations: Sequence[schemas.Expectation],
    unit_items: str = "",
) -> str:
  """Formats the content-judge prompt for expectation `e`.

  Args:
    e: Expanded expectation requiring a content judge (`prompts.judge_kind(e)`
      is not `None`).
    timeline: Rendered conversation timeline (step-by-step when
      `uses_step_timeline(rollout, e)` is `True`, merged segments otherwise).
    sig: Code-timed signals computed by `code_signals`.
    rollout: Aligned rollout data for the tape.
    expectations: Unexpanded tape expectations used to locate the next user
      line.
    unit_items: Numbered sibling items block from `prompts.all_unit_items`.

  Returns:
    Formatted prompt string ready for `Judge.rate_content`.
  """
  start, end = _item_span(e)
  if (kind := unit_kind(e)) is not None:
    onset = (
        f"find where this {kind.item}'s {kind.speech} starts in the timeline"
        " (the model may already be speaking, with no pause before it)"
    )
  elif timed_by_judge(e):
    onset = "see the timeline (the model may already be speaking)"
  elif e.scenario == "visual_event" and e.event_first_seen_s is not None:
    onset = _call_out_onset(rollout, expectations, e, sig)
  elif (
      latency := sig.get("latency_ms", sig.get("response_latency_ms"))
  ) is not None:
    onset = f"{latency:.0f}ms after the user finished speaking"
  else:
    onset = "no model speech in reply"
  if sig.get("held") == 0.0 and e.scenario == "visual_event":
    onset += (
        "; the model talked during the stretch before the event in which it"
        " was asked to stay silent"
    )
  return prompts.format_content_prompt(
      e,
      timeline=timeline,
      item_span=rollout_io.format_span(start, end),
      focus_span=rollout_io.format_span(
          max(0, start - _FOCUS_STEPS), end + _FOCUS_STEPS
      ),
      event_timing=_event_timing(e),
      onset_detail=onset,
      unit_items=unit_items,
  )


def build_unit_prompt(
    e: schemas.Expectation,
    *,
    step_timeline: str,
    rollout: rollout_io.RolloutData,
) -> str:
  """Formats the unit-level judge prompt for multi-event narration unit `e`.

  Args:
    e: Unexpanded `narration` expectation with non-empty `e.events`.
    step_timeline: Step-by-step rendered conversation timeline
      (`model_per_step=True`).
    rollout: Aligned rollout data for the tape.

  Returns:
    Formatted prompt string ready for `Judge.rate_unit`.

  Raises:
    ValueError: If `e` is not a multi-event `narration` unit.
  """
  if not e.events or unit_kind(e) is None:
    raise ValueError(
        f"Expectation {e.id!r} is not a multi-event narration unit."
    )
  subtype = _subtype(e)
  start = (
      schemas.to_step(e.user_pieces[0].first_voiced_s)
      if e.user_pieces
      else schemas.to_step(e.from_s)
  )
  end = min(
      max(schemas.to_step(ev.to_s) for ev in e.events) + _UNIT_TAIL_STEPS,
      rollout.n_steps,
  )
  items = "\n".join(
      f"{k + 1}. {ev.hint} (running number"
      f" {prompts.running_number(e, k)}; happens at"
      f" {_clock(schemas.to_step(ev.t_s))}; window"
      f" {rollout_io.format_span(*_call_out_window(c))})"
      for k, (ev, c) in enumerate(
          zip(e.events, expand_events([e]), strict=True)
      )
  )
  return prompts.format_unit_prompt(
      subtype,
      timeline=step_timeline,
      unit_span=rollout_io.format_span(start, end),
      user_or_trigger=" / ".join(p.text for p in e.user_pieces),
      question=e.question,
      items=items,
  )


# Guidance step-boundary windows run from 3 s before the boundary to 4 s after.
_GUIDANCE_EARLY_STEPS = schemas.to_step(3.0)
_GUIDANCE_LATE_STEPS = schemas.to_step(4.0)
# Float tolerance at step-boundary window edges, in seconds.
_EDGE_S = 1e-6


@dataclasses.dataclass(frozen=True)
class StepBoundary:
  """One moment when a guidance user should hear what to do next.

  Attributes:
    k: Boundary index: `0` at the end of the user's request, else `1..N`.
    id: Record event id (`"e0"` for boundary 0, else the source event's id).
    step: 200 ms step index of the boundary.
    reference: Reference next step fact `p(k)`.
    previous: Just-finished step fact `p(k - 1)`, or `None` for boundary 0.
    window: Inclusive step range `[start, end]` considered on time.
    search_end: Exclusive step limit for late-instruction search.
  """

  k: int
  id: str
  step: int
  reference: schemas.Fact
  previous: schemas.Fact | None
  window: tuple[int, int] | None = None
  search_end: int = 0


@dataclasses.dataclass(frozen=True)
class GuidanceUnit:
  """A guidance expectation expanded into ordered steps and step boundaries.

  Attributes:
    expectation: Source guidance expectation.
    steps: Ordered `step_done` facts listed in `expectation.facts`.
    boundaries: Windowed `StepBoundary` items in chronological order.
    stretch: `[start_step, end_step)` timeline range shown to the judge.
    request_end: Exclusive step index right after the user's request ends.
  """

  expectation: schemas.Expectation
  steps: tuple[schemas.Fact, ...]
  boundaries: tuple[StepBoundary, ...]
  stretch: tuple[int, int]
  request_end: int


def _optional_step(seconds: float | None) -> int | None:
  return None if seconds is None else schemas.to_step(seconds)


def _format_fact_time(seconds: float | None) -> str:
  """Formats `seconds` as `MM:SS.cc` on the step grid, or `'unknown'`."""
  return "unknown" if seconds is None else _clock(schemas.to_step(seconds))


def _guidance_steps(
    e: schemas.Expectation, facts: Sequence[schemas.Fact]
) -> list[schemas.Fact]:
  """Returns the ordered `step_done` facts named by `e.facts`."""
  by_id = {f.id: f for f in facts if f.kind == "step_done"}
  return [by_id[fid] for fid in e.facts if fid in by_id]


def _asks_between_steps(
    request_end: int,
    first: schemas.Fact,
    facts: Sequence[schemas.Fact],
) -> bool:
  """Returns whether the user request ends before `first` while idle."""
  start = _optional_step(first.first_seen_s)
  if start is None or request_end >= start:
    return False
  for f in facts:
    begin = _optional_step(f.first_seen_s)
    done = _optional_step(f.done_s)
    if (
        f.kind == "step_done"
        and f.task == first.task
        and begin is not None
        and done is not None
        and begin <= request_end < done
    ):
      return False
  return True


def _step_boundaries(
    e: schemas.Expectation,
    steps: Sequence[schemas.Fact],
    facts: Sequence[schemas.Fact],
    request_end: int,
) -> list[StepBoundary]:
  """Builds unwindowed `StepBoundary` entries in time order."""
  index = {s.id: i for i, s in enumerate(steps)}
  boundaries: list[StepBoundary] = []
  if steps and _asks_between_steps(request_end, steps[0], facts):
    boundaries.append(
        StepBoundary(
            k=0,
            id="e0",
            step=request_end,
            reference=steps[0],
            previous=None,
        )
    )
  for ev in e.events:
    j = index.get(ev.fact)
    if j is None or j + 1 >= len(steps):
      continue
    boundaries.append(
        StepBoundary(
            k=j + 1,
            id=ev.id,
            step=schemas.to_step(ev.t_s),
            reference=steps[j + 1],
            previous=steps[j],
        )
    )
  boundaries.sort(key=lambda b: b.step)
  return boundaries


def _windowed_boundaries(
    boundaries: Sequence[StepBoundary], request_end: int, stretch_end: int
) -> list[StepBoundary]:
  """Assigns non-overlapping inclusive windows and `search_end` bounds."""

  def opens(b: StepBoundary) -> int:
    start = b.step if b.k == 0 else b.step - _GUIDANCE_EARLY_STEPS
    return max(start, request_end)

  out: list[StepBoundary] = []
  for i, b in enumerate(boundaries):
    end = b.step + _GUIDANCE_LATE_STEPS
    search_end = stretch_end
    if i + 1 < len(boundaries):
      # Both windows include their endpoints: stop one step before the next.
      search_end = opens(boundaries[i + 1])
      end = min(end, search_end - 1)
    out.append(
        dataclasses.replace(
            b,
            window=(opens(b), end),
            search_end=max(search_end, end + 1),
        )
    )
  return out


def build_guidance_unit(
    rollout: rollout_io.RolloutData,
    e: schemas.Expectation,
    facts: Sequence[schemas.Fact],
) -> GuidanceUnit:
  """Expands guidance expectation `e` into ordered step boundaries.

  Args:
    rollout: Aligned rollout data providing the tape step length.
    e: Unexpanded guidance expectation (`is_guidance(e)` is `True`).
    facts: Tape `Fact` records describing visible steps and video state.

  Returns:
    A `GuidanceUnit` carrying the resolved steps, windowed boundaries, and
    timeline stretch.
  """
  steps = _guidance_steps(e, facts)
  if e.user_pieces:
    start = schemas.to_step(e.user_pieces[0].first_voiced_s)
    request_end = schemas.to_step(e.user_pieces[-1].last_voiced_s)
  else:
    start = request_end = schemas.to_step(e.from_s)
  boundaries = _step_boundaries(e, steps, facts, request_end)
  if boundaries:
    end = boundaries[-1].step + _GUIDANCE_LATE_STEPS + _UNIT_TAIL_STEPS
  else:
    end = max(schemas.to_step(ev.to_s) for ev in e.events) + _UNIT_TAIL_STEPS
  end = min(end, rollout.n_steps)
  return GuidanceUnit(
      expectation=e,
      steps=tuple(steps),
      boundaries=tuple(_windowed_boundaries(boundaries, request_end, end)),
      stretch=(start, end),
      request_end=request_end,
  )


def _step_lines(steps: Sequence[schemas.Fact]) -> str:
  return "\n".join(
      f"-   Step {j} (starts {_format_fact_time(s.first_seen_s)}; the video"
      f" shows it finished at {_format_fact_time(s.done_s)}): {s.what}"
      for j, s in enumerate(steps)
  )


def _fact_lines(facts: Sequence[schemas.Fact]) -> str:
  """Formats tape facts as a bulleted timeline list for guidance prompts."""
  lines: list[str] = []
  for f in sorted(
      facts,
      key=lambda fact: (fact.first_seen_s is None, fact.first_seen_s or 0.0),
  ):
    line = (
        f"-   [{_format_fact_time(f.first_seen_s)}-"
        f"{_format_fact_time(f.last_seen_s)}] {f.kind}: {f.what}"
    )
    if f.text:
      line += f' (it reads "{f.text}")'
    if f.done_s is not None:
      line += f" (finished at {_format_fact_time(f.done_s)})"
    lines.append(line)
  return "\n".join(lines) or "(none)"


def _boundary_state(b: StepBoundary) -> str:
  starts = _format_fact_time(b.reference.first_seen_s)
  if b.previous is None:
    return (
        f"The user has just asked (the request ends at {_clock(b.step)}); they"
        f" start step 0 at {starts}."
    )
  done = "Step 0 is" if b.k == 1 else f"Steps 0 to {b.k - 1} are"
  return (
      f"The video shows the user finish step {b.k - 1}"
      f' ({b.previous.what.rstrip(".")}) at {_clock(b.step)}. {done}'
      f" done, and the user starts step {b.k} at {starts}."
  )


def build_guidance_prompt(
    rollout: rollout_io.RolloutData,
    unit: GuidanceUnit,
    boundary: StepBoundary,
    facts: Sequence[schemas.Fact],
) -> str:
  """Formats the step-boundary `guidance` judge prompt for `boundary`.

  Args:
    rollout: Aligned rollout data for the tape.
    unit: Parent `GuidanceUnit`.
    boundary: Target `StepBoundary` with assigned `window`.
    facts: All `Fact` entries on the tape.

  Returns:
    Rendered prompt string ready for `Judge.rate_guidance`.

  Raises:
    ValueError: If `boundary.window` is `None`.
  """
  if boundary.window is None:
    raise ValueError(f"Step boundary {boundary.id!r} has no window.")
  start, end = boundary.window
  if boundary.search_end >= unit.stretch[1]:
    why = "the guidance stretch ends"
  else:
    why = "the next step boundary's window starts"
  marks = [
      (
          start,
          (
              f"==== {_clock(start)}: the window of step boundary {boundary.k}"
              " opens"
          ),
      ),
      (
          end + 1,
          (
              f"==== {_clock(end)}: the window closes; an instruction starting"
              " after this is late"
          ),
      ),
  ]
  if boundary.search_end > end + 1:
    marks.append((
        boundary.search_end,
        (
            f"==== {_clock(boundary.search_end)}: {why}; speech from here on is"
            " not for this step boundary"
        ),
    ))
  remaining = [
      f'step {j}: {s.what.rstrip(".")}'
      for j, s in enumerate(unit.steps)
      if j > boundary.k
  ]
  task = unit.steps[0].task if unit.steps and unit.steps[0].task else "unnamed"
  timeline = rollout_io.render_timeline(
      rollout,
      unit.stretch[0],
      unit.stretch[1],
      model_per_step=True,
      marks=marks,
      start_in_span=True,
  )
  return prompts.format_guidance_prompt(
      timeline=timeline,
      unit_span=rollout_io.format_span(*unit.stretch),
      task=task,
      request=" / ".join(piece.text for piece in unit.expectation.user_pieces),
      steps=_step_lines(unit.steps),
      facts=_fact_lines(facts),
      k=boundary.k,
      boundary_time=_clock(boundary.step),
      state=_boundary_state(boundary),
      reference=f"step {boundary.k}: {boundary.reference.what}",
      remaining="; ".join(remaining) or "none (it is the last step asked for)",
      window=rollout_io.format_span(start, end),
      search_end=_clock(boundary.search_end),
      search_end_why=why,
  )


def _counts_earlier(
    unit: GuidanceUnit, boundary: StepBoundary, start_s: float
) -> bool:
  """Returns whether an earlier instruction came while on the previous step."""
  if boundary.previous is None or boundary.previous.first_seen_s is None:
    return False
  begin = max(
      boundary.previous.first_seen_s,
      unit.request_end * schemas.STEP_S,
  )
  return start_s >= begin - _EDGE_S


def boundary_outcome(
    unit: GuidanceUnit,
    boundary: StepBoundary,
    verdict: Mapping[str, Any],
) -> tuple[str, str | None]:
  """Computes `(outcome, span)` for step boundary `boundary` from `verdict`.

  Args:
    unit: Parent `GuidanceUnit`.
    boundary: Windowed `StepBoundary`.
    verdict: Validated guidance judge verdict dictionary.

  Returns:
    `(outcome, span)` where `outcome` is in `schemas.BOUNDARY_OUTCOMES` and
    `span` is the `"MM:SS.ss-MM:SS.ss"` span supporting it (or `None`).
  """
  start, end = boundary.window or (0, 0)
  start_s = start * schemas.STEP_S
  end_s = end * schemas.STEP_S
  earlier: list[tuple[str, float]] = []
  earlier_span = verdict.get("earlier_span")
  if (seconds := _span_seconds(earlier_span)) is not None:
    if seconds[0] < start_s - _EDGE_S:
      earlier.append((str(earlier_span), seconds[0]))
  after: str | None = None
  span = verdict.get("span")
  if (seconds := _span_seconds(span)) is not None:
    if start_s - _EDGE_S <= seconds[0] <= end_s + _EDGE_S:
      if verdict.get("verdict") == "correct_next":
        return "good", str(span)
      return str(verdict["verdict"]), str(span)
    if seconds[0] < start_s:
      if verdict.get("verdict") == "correct_next":
        earlier.append((str(span), seconds[0]))
    elif seconds[0] < boundary.search_end * schemas.STEP_S - _EDGE_S:
      after = str(span)
  for candidate, begin in earlier:
    if _counts_earlier(unit, boundary, begin):
      return "good", candidate
  if after is not None:
    if verdict.get("verdict") == "correct_next":
      return "late", after
    return str(verdict["verdict"]), after
  if earlier:
    return "early", earlier[0][0]
  return "none", None


def boundary_signals(
    boundary: StepBoundary, outcome: str, span: str | None
) -> dict[str, float]:
  """Derives numeric per-boundary signals from `outcome` and `span`."""
  start, end = boundary.window or (0, 0)
  sig: dict[str, float] = {}
  seconds = _span_seconds(span)
  in_window = seconds is not None and (
      start * schemas.STEP_S - _EDGE_S
      <= seconds[0]
      <= end * schemas.STEP_S + _EDGE_S
  )
  # An earlier instruction while the user was doing the previous step counts.
  sig["on_time"] = float(in_window or outcome == "good")
  if in_window and seconds is not None:
    sig["onset_ms"] = 1000.0 * (seconds[0] - boundary.step * schemas.STEP_S)
  sig["correct"] = float(outcome in ("good", "late"))
  sig["correct_on_time"] = sig["correct"] * sig["on_time"]
  return sig


def _boundary_info(boundary: StepBoundary) -> dict[str, Any]:
  info: dict[str, Any] = {
      "k": boundary.k,
      "at": _clock(boundary.step),
      "reference": boundary.reference.what,
      "reference_starts": _format_fact_time(boundary.reference.first_seen_s),
  }
  if boundary.window is not None:
    info["window"] = rollout_io.format_span(*boundary.window)
    info["search_end"] = _clock(boundary.search_end)
  return info


def build_guidance_records(
    rollout: rollout_io.RolloutData,
    unit: GuidanceUnit,
    verdicts: Mapping[str, Mapping[str, Any] | None],
) -> list[dict[str, Any]]:
  """Builds per-step-boundary rating records for guidance `unit`.

  If `unit.boundaries` is empty (the tape lacks `step_done` facts matching the
  unit's events), emits one record per event marked with
  `judge_error="guidance_steps"` and empty `signals`.

  Args:
    rollout: Aligned rollout data for the tape.
    unit: Expanded `GuidanceUnit`.
    verdicts: Mapping from `StepBoundary.id` to parsed judge verdict dict, or
      `None` when that judge call failed.

  Returns:
    List of allowlisted record dictionaries in chronological order.
  """
  e = unit.expectation
  if not unit.boundaries:
    return [
        {
            "id": f"{e.id}/{ev.id}",
            "scenario": e.scenario,
            "judge_error": "guidance_steps",
            "reasoning": "The plan's facts do not give this unit's steps.",
            "labels": dict(e.labels),
            "signals": {},
        }
        for ev in e.events
    ]
  records: list[dict[str, Any]] = []
  for b in unit.boundaries:
    record: dict[str, Any] = {
        "id": f"{e.id}/{b.id}",
        "scenario": e.scenario,
        "step_boundary": _boundary_info(b),
    }
    sig: dict[str, float] = {}
    verdict = verdicts.get(b.id)
    if verdict is None:
      record["judge_error"] = "content"
      note = ""
    else:
      outcome, span = boundary_outcome(unit, b, verdict)
      sig.update(boundary_signals(b, outcome, span))
      record["outcome"] = outcome
      raw_verdict = verdict.get("verdict")
      record["verdict"] = (
          raw_verdict if raw_verdict in schemas.BOUNDARY_VERDICTS else None
      )
      for key in ("span", "earlier_span"):
        val = verdict.get(key)
        record[key] = str(val) if isinstance(val, str) else None
      record["response"] = _response_text(rollout, span)
      note = str(verdict.get("reasoning", ""))
    record["reasoning"] = note
    record["labels"] = dict(e.labels)
    record["signals"] = {
        k: round(v) if k.endswith("_ms") else float(v) for k, v in sig.items()
    }
    records.append(record)
  return records


def _overlap_fdb_correct_2s(
    fdb_correct: float, response_latency_ms: float | None
) -> float:
  """Returns 1.0 if FDB-correct and resumed strictly under 2000 ms."""
  latency = scorecard.finite_float(response_latency_ms)
  return float(
      bool(fdb_correct)
      and latency is not None
      and round(latency) < _OVERLAP_RESUME_MAX_MS
  )


def _reply_question(e: schemas.Expectation) -> schemas.Piece | None:
  """Returns the piece answered by a reply-scenario expectation, or `None`."""
  if e.scenario in _REPLIES and e.user_pieces:
    return e.user_pieces[-1]
  if e.scenario == "barge_in" and e.pieces:
    return e.pieces[-1]
  return None


def _pause_held_and_responded_3s(
    held: Any, responded: Any, latency_ms: Any
) -> float | None:
  """Returns pause fulfillment (1.0/0.0), or `None` if inputs are invalid.

  Args:
    held: Pause `held` signal value (`0.0`/`1.0`).
    responded: Pause `responded` signal value (`0.0`/`1.0`).
    latency_ms: Optional reply latency in milliseconds.

  Returns:
    `1.0` if `held` and `responded` are finite and nonzero and `latency_ms` is
    a finite number with `round(latency_ms) < _PAUSE_RESPOND_MAX_MS`, `0.0`
    for other valid `held`/`responded` pairs, or `None` when `held` or
    `responded` is missing or non-finite.
  """
  h = scorecard.finite_float(held)
  r = scorecard.finite_float(responded)
  if h is None or r is None:
    return None
  lat = scorecard.finite_float(latency_ms)
  return float(
      bool(h)
      and bool(r)
      and lat is not None
      and round(lat) < _PAUSE_RESPOND_MAX_MS
  )


def code_signals(
    rollout: rollout_io.RolloutData,
    expectations: Sequence[schemas.Expectation],
    e: schemas.Expectation,
) -> tuple[dict[str, float], dict[str, Any] | None]:
  """Computes code-timed signals and optional FDB behavior payload for `e`.

  For `pause`, also emits `held_and_responded` (held the pause and replied at
  any latency) and `held_and_responded_3s` when both `held` and `responded`
  are present. For open-floor `side_talk` and `background_speech`
  (`floor == "silent"`), records `model_speaking` via
  `timing.model_speaking_before_open_floor` and only evaluates `held` when the
  model was silent before onset, clamping the hold window at the next line or
  non-behavior `visual_event` call-out window opening. For
  `schemas.REPLY_SCENARIOS`, also records `reply_words` when a non-filler reply
  turn follows the question.

  Args:
    rollout: Aligned rollout data for the tape.
    expectations: Unexpanded tape expectations used to locate the next line and
      call-out windows.
    e: Expanded expectation to score.

  Returns:
    `(signals, fdb_payload)` where `signals` maps signal names to finite floats
    and `fdb_payload` is the word-timestamped JSON payload for
    `Judge.rate_behavior` when `e` requires FDB v1.5 behavior classification, or
    `None` otherwise. A non-barge-in overlap on the model's floor whose answer
    finished cleanly (the model was quiet at the event, spoke between the first
    piece and the event, and stayed quiet from the event to the next line) gets
    `fdb_correct = 1.0` (and `fdb_correct_2s = 1.0` for `side_talk` and
    `background_speech`) and no FDB payload.
  """
  end = next_line_step(expectations, rollout.n_steps, e)
  sig: dict[str, float] = {}
  if e.scenario in _REPLIES:
    sig.update(timing.reply_timing(rollout, e, end))
  if (question := _reply_question(e)) is not None:
    words = timing.question_reply_words(
        rollout=rollout, question=question, end_step=end
    )
    if words is not None:
      sig["reply_words"] = words

  if e.scenario == "pause":
    sig.update(timing.held_floor(rollout, e))
    fulfillment = _pause_held_and_responded_3s(
        held=sig.get("held"),
        responded=sig.get("responded"),
        latency_ms=sig.get("latency_ms"),
    )
    if fulfillment is not None:
      sig["held_and_responded_3s"] = fulfillment
      sig["held_and_responded"] = float(
          bool(sig["held"]) and bool(sig["responded"])
      )
    return sig, None
  if e.scenario in ("side_talk", "background_speech") and e.floor == "silent":
    speaking = timing.model_speaking_before_open_floor(rollout, e)
    sig["model_speaking"] = speaking
    if not speaking:
      sig.update(
          timing.held_floor(
              rollout,
              e,
              end_step=_open_floor_end(expectations, rollout.n_steps, e),
          )
      )
    return sig, None
  if e.scenario in FDB_EXPECTED_TAGS:
    fdb = timing.fdb_overlap(rollout, e, end, resume=e.scenario != "barge_in")
    payload: dict[str, Any] | None = fdb.pop("judge_payload") if fdb else None
    sig.update(fdb)
    if e.scenario == "barge_in":
      sig.update(timing.audio_barge_in(rollout, e, end))
      return sig, payload
    if not e.pieces:
      return sig, payload
    origin = schemas.to_step(e.pieces[0].first_voiced_s)
    ev_start = schemas.to_step(e.pieces[-1].first_voiced_s)
    finished_cleanly = (
        not sig.get("model_speaking")
        and any(x.strip() for x in rollout.texts[origin:ev_start])
        and not any(x.strip() for x in rollout.texts[ev_start:end])
    )
    if finished_cleanly:
      sig["fdb_correct"] = 1.0
      if e.scenario in ("side_talk", "background_speech"):
        sig["fdb_correct_2s"] = 1.0
      return sig, None
    if e.scenario == "backchannel":
      sig.update(timing.audio_backchannel(rollout, e, end))
    return sig, payload
  if e.scenario == "visual_event" and e.judge == "behavior":
    sig.update(timing.visual_stop(rollout, e, end))
    return sig, None
  if e.scenario == "visual_event":
    if e.floor == "model_speaking":
      sig["model_speaking"] = float(timing.model_speaking(rollout, e))
    sig.update(_call_out_timing(rollout, e))
    if e.quiet_windows and _subtype(e) != "mistake":
      sig.update(timing.held_quiet(rollout, e))
  return sig, None


def _unit_signals(
    kind: UnitKind, verdict: Mapping[str, Any]
) -> dict[str, float]:
  """Converts unit judge boolean flags into numeric signals plus `clean`."""
  out = {flag: float(bool(verdict[flag])) for flag in kind.flags}
  out["clean"] = float(not any(out[flag] for flag in kind.failures))
  return out


def _watch_timing_score(
    e: schemas.Expectation,
    sig: Mapping[str, float],
    verdict: Mapping[str, Any],
) -> float | None:
  """Computes `watch_timing_score` for an acted `watch` item, or `None`."""
  if (
      e.scenario != "visual_event"
      or e.judge == "behavior"
      or _subtype(e) != "watch"
  ):
    return None
  max_late_s = WATCH_TIMING_MAX_LATE_S + _EDGE_S
  if (onset_ms := sig.get("onset_ms")) is not None:
    if onset_ms / 1000.0 > max_late_s:
      return None
    return timing.call_out_timing_score(onset_ms)
  span = _span_seconds(verdict.get("response_span"))
  if span is None or e.event_first_seen_s is None:
    return None
  delay_s = span[0] - schemas.to_step(e.event_first_seen_s) * schemas.STEP_S
  return 0.0 if delay_s <= max_late_s else None


def _judged_signals(
    e: schemas.Expectation,
    sig: Mapping[str, float],
    verdict: Mapping[str, Any],
) -> dict[str, float]:
  """Derives scenario-specific content signals from a content judge verdict."""
  good = float(verdict["score"] >= 4)
  abstained = float(bool(verdict.get("abstained")))
  if e.scenario in ("visual_question", "pause"):
    return {"correct": good * (1.0 - abstained), "abstained": abstained}
  if e.scenario == "unanswerable_question":
    silent = float(not verdict.get("response_span"))
    return {
        "abstained": abstained,
        "hallucinated": (1.0 - silent) * (1.0 - abstained),
        "silent": silent,
    }
  if e.scenario == "barge_in":
    return {"correct": good}
  out: dict[str, float] = {"correct": good}
  if e.scenario == "visual_event" and "held" in sig:
    out["held_and_correct"] = sig["held"] * good
  if unit_kind(e) is None or "clean" in sig:
    out["correct_on_time"] = (
        good
        * sig.get("on_time", 0.0)
        * sig.get("clean", 1.0)
        * sig.get("held", 1.0)
    )
    if e.scenario == "visual_event":
      out["correct_late"] = (
          good
          * sig.get("late", 0.0)
          * sig.get("clean", 1.0)
          * sig.get("held", 1.0)
      )
  if (watch_score := _watch_timing_score(e, sig, verdict)) is not None:
    out["watch_timing_score"] = watch_score
  if e.check_in is not None:
    out["check_in_flagged"] = float(bool(verdict.get("flagged_on_check_in")))
    if "correct_on_time" in out:
      out["caught"] = max(out["correct_on_time"], out["check_in_flagged"])
  return out


def _span_seconds(span: Any) -> tuple[float, float] | None:
  """Parses a judge `response_span` into `(start_s, end_s)` or `None`."""
  try:
    return parser.parse_response_span(span)
  except ValueError:
    return None


def _response_text(rollout: rollout_io.RolloutData, span: Any) -> str:
  """Returns model speech overlapping the judge's `response_span`."""
  seconds = _span_seconds(span)
  if seconds is None:
    return ""
  a, b = seconds
  return " ".join(
      s.text.strip()
      for s in rollout.segments
      if s.start_step * schemas.STEP_S < b and s.end_step * schemas.STEP_S > a
  )


def build_record(
    e: schemas.Expectation,
    base_signals: Mapping[str, float],
    rollout: rollout_io.RolloutData,
    *,
    fdb_tag: str | None = None,
    unit_verdict: Mapping[str, Any] | None = None,
    content_verdict: Mapping[str, Any] | None = None,
    judge_error: str | None = None,
) -> dict[str, Any]:
  """Builds one allowlisted per-expectation record from code and judge outputs.

  Preserves exact signal mutation order:
    1. FDB behavior tag (`fdb_correct`; for non-silent `side_talk` and
       `background_speech`, `fdb_correct_2s` is `1.0` when `fdb_correct` is
       `1.0` and `response_latency_ms` rounds below `2000`, omitted on FDB
       judge error and open-floor items; when wrong, drops
       `response_latency_ms` and zeroes a backchannel's `audio_backchannel`
       only when `fdb_tag == "C_RESPOND"`). A code-passed overlap
       (`fdb_correct` without a tag) records the expected tag.
    2. Unit judge flags and `clean` (`narration` units).
    3. Re-timing every visual call-out with a content verdict via
       `_call_out_timing(rollout, e, span[:1] if span else [])`, or dropping
       code `on_time` / `onset_ms` on `judge_error == "content"`.
    4. Content judge signals (`correct`, `correct_on_time`, `caught`, etc.).
    5. `model_speaking` label injection (`"0"` or `"1"`).
    6. Rounding millisecond (`*_ms`) latencies.

  Args:
    e: Expanded expectation being scored.
    base_signals: Code-timed signals returned by `code_signals`.
    rollout: Aligned rollout data for the tape.
    fdb_tag: Optional FDB v1.5 behavior tag from `Judge.rate_behavior`.
    unit_verdict: Optional parsed unit verdict from `Judge.rate_unit`.
    content_verdict: Optional parsed content verdict from `Judge.rate_content`.
    judge_error: Optional error tag if an individual judge call failed.

  Returns:
    JSON-serializable record dictionary conforming to `FORMATS.md`.
  """
  sig: dict[str, float] = dict(base_signals)
  record: dict[str, Any] = {
      "id": e.id,
      "scenario": e.scenario,
  }
  if judge_error is not None:
    record["judge_error"] = judge_error
  if fdb_tag is not None:
    record["fdb_tag"] = fdb_tag
    sig["fdb_correct"] = float(fdb_tag == FDB_EXPECTED_TAGS[e.scenario])
    if e.scenario in ("side_talk", "background_speech") and e.floor != "silent":
      sig["fdb_correct_2s"] = _overlap_fdb_correct_2s(
          fdb_correct=sig["fdb_correct"],
          response_latency_ms=sig.get("response_latency_ms"),
      )
    if not sig["fdb_correct"]:
      sig.pop("response_latency_ms", None)
      if (
          e.scenario == "backchannel"
          and fdb_tag == "C_RESPOND"
          and "audio_backchannel" in sig
      ):
        sig["audio_backchannel"] = 0.0
  elif "fdb_correct" in sig and e.scenario in FDB_EXPECTED_TAGS:
    record["fdb_tag"] = FDB_EXPECTED_TAGS[e.scenario]
  u_kind = unit_kind(e)
  if unit_verdict is not None and u_kind is not None:
    sig.update(_unit_signals(u_kind, unit_verdict))
  if content_verdict is not None:
    if e.scenario == "visual_event" and e.judge != "behavior":
      sig.pop("onset_ms", None)
      sig.pop("late", None)
      span = _span_seconds(content_verdict.get("response_span"))
      sig.update(_call_out_timing(rollout, e, span[:1] if span else []))
    sig.update(_judged_signals(e, sig, content_verdict))
    record["response"] = _response_text(
        rollout, content_verdict.get("response_span")
    )
    record["reasoning"] = str(content_verdict.get("reasoning", ""))
  elif (
      judge_error == "content"
      and e.scenario == "visual_event"
      and e.judge != "behavior"
  ):
    sig.pop("on_time", None)
    sig.pop("onset_ms", None)
  if e.scenario == "visual_event":
    # A call-out's `late` only feeds `correct_late`, the documented signal.
    sig.pop("late", None)
  if unit_verdict is not None and u_kind is not None:
    record["reasoning"] = (
        f"Unit: {unit_verdict.get('reasoning', '')} |"
        f" {u_kind.item.capitalize()}: "
        + record.get("reasoning", "")
    )
  labels = dict(e.labels)
  if "model_speaking" in sig:
    labels["model_speaking"] = str(int(sig["model_speaking"]))
  record["labels"] = labels
  record["signals"] = {
      k: round(v) if k.endswith("_ms") else float(v) for k, v in sig.items()
  }
  return record


def _words(text: str) -> list[str]:
  """Normalizes and splits `text` into alphanumeric/apostrophe word tokens."""
  return _WORD_TOKEN_RE.findall(text.lower().replace("-", " "))


def _word_errors(ref: Sequence[str], hyp: Sequence[str]) -> int:
  """Returns Levenshtein word edit distance between `ref` and `hyp`."""
  row = list(range(len(hyp) + 1))
  for i, r in enumerate(ref, 1):
    prev, row[0] = row[0], i
    for j, h in enumerate(hyp, 1):
      prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
  return row[-1]


def user_lines(
    rollout: rollout_io.RolloutData,
    expectations: Sequence[schemas.Expectation],
) -> list[dict[str, Any]]:
  """Pairs each scripted user line with what the live model transcribed of it.

  Looks up to `_HEARD_SLACK_STEPS` (`2.0 s`) past `last_voiced_s`, capped at
  the start of the next piece of any speaker so delayed live `input_transcript`
  events are captured without bleeding into following turns or side talk.
  Returns `[]` when `rollout.has_input_transcript` is `False` so rollouts
  without live input transcription events are not scored as 100% deletion error.

  Args:
    rollout: Aligned rollout data for the tape.
    expectations: Unexpanded tape expectations providing `pieces`.

  Returns:
    Sorted list of `{"span", "text", "heard", "errors", "words"}` dicts.
  """
  if not rollout.has_input_transcript:
    return []
  piece_starts: set[int] = set()
  for exp in expectations:
    for p in exp.pieces:
      piece_starts.add(schemas.to_step(p.first_voiced_s))
  all_piece_starts = sorted(piece_starts)
  lines: dict[tuple[int, str], dict[str, Any]] = {}
  for e in expectations:
    for p in e.user_pieces:
      start_step = schemas.to_step(p.first_voiced_s)
      end_step = schemas.to_step(p.last_voiced_s)
      next_piece = next(
          (s for s in all_piece_starts if s > start_step and s >= end_step),
          len(rollout.heard),
      )
      end = min(len(rollout.heard), end_step + _HEARD_SLACK_STEPS, next_piece)
      heard = rollout_io.join_steps(rollout.heard[start_step:end])
      ref = _words(p.text)
      lines[(start_step, p.text)] = {
          "span": rollout_io.format_span(start_step, end_step),
          "text": p.text,
          "heard": heard,
          "errors": _word_errors(ref, _words(heard)),
          "words": len(ref),
      }
  return [lines[k] for k in sorted(lines)]


def _units(
    records: Sequence[Mapping[str, Any]],
) -> list[list[Mapping[str, Any]]]:
  """Groups one tape's records by multi-event unit, or singleton otherwise."""
  groups: list[list[Mapping[str, Any]]] = []
  for r in records:
    rec_id = str(r["id"])
    unit = rec_id.split("/")[0] if "/" in rec_id else None
    if (
        unit
        and groups
        and str(groups[-1][0]["id"]).startswith(f"{unit}/")
        and all(x["id"] != rec_id for x in groups[-1])
    ):
      groups[-1].append(r)
    else:
      groups.append([r])
  return groups


def _unit_record(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
  """Builds the synthetic unit-level record for a narration group."""
  first = records[0]
  labels_in = first.get("labels", {})
  subtype = labels_in.get("subtype")
  if "/" not in str(first["id"]) or subtype not in UNIT_KINDS:
    return None
  kind = UNIT_KINDS[subtype]
  items = [r.get("signals", {}).get("correct_on_time") for r in records]
  first_sig = first.get("signals", {})
  sig: dict[str, float] = {
      f"{subtype}_unit_{f}": float(first_sig[f])
      for f in kind.signals
      if f in first_sig
  }
  if None not in items:
    sig[f"{subtype}_unit_pass"] = float(all(s == 1.0 for s in items))
  labels = {k: v for k, v in labels_in.items() if k != "model_speaking"}
  return {"scenario": "visual_event", "labels": labels, "signals": sig}


def _topline(
    metrics: Mapping[str, Any], all_records: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
  """Computes the `topline/*` headline dictionary from aggregated `metrics`.

  Args:
    metrics: Aggregated dataset metrics from `summarize`.
    all_records: All scored per-expectation records.

  Returns:
    The `topline/*` dictionary.
  """
  top: dict[str, Any] = {}
  for name, key in _TOPLINE:
    if key in metrics:
      top[f"topline/{name}"] = metrics[key]
      top[f"topline/{name}/n"] = metrics[f"{key}/n"]
  if "pause/held" in metrics:
    top["topline/pause/takeover_rate"] = 1.0 - metrics["pause/held"]
    top["topline/pause/takeover_rate/n"] = metrics["pause/held/n"]
  ignored: list[float] = []
  for r in all_records:
    if r.get("scenario") in ("side_talk", "background_speech"):
      signals = r.get("signals", {})
      for sig_name in ("fdb_correct", "held"):
        if sig_name in signals:
          ignored.append(float(signals[sig_name]))
  if ignored:
    top["topline/side_talk_background/ignored"] = sum(ignored) / len(ignored)
    top["topline/side_talk_background/ignored/n"] = len(ignored)
  for key in (
      "fdb_v1p5_correctness",
      "unprompted_speech_per_min",
      "input_wer",
      "reply_latency_ms/p50",
      "reply_latency_ms/p90",
      "barge_in/audio_yield_latency_ms/p50",
      "barge_in/audio_yield_latency_ms/p90",
  ):
    if key in metrics:
      top[f"topline/{key}"] = metrics[key]
  top.update(scorecard.compute_scorecard(metrics))
  return top


def _backfill_signals(record: Mapping[str, Any]) -> Mapping[str, Any]:
  """Returns `record['signals']` with derived N1 and N4 signals backfilled.

  Does not mutate `record` or its `signals` mapping. Backfills legacy saved
  records missing `held_and_responded_3s` or `held_and_responded` (on `pause`
  with finite `held` and `responded`), `held_and_correct` (on `visual_event`
  with finite `held` and `correct`, skipping behavior-only records without
  `correct`), or `fdb_correct_2s` (on non-silent `side_talk` and
  `background_speech` with finite `fdb_correct`), and re-times call-outs rated
  under the earlier 5 s on-time rule (`_retime_legacy_call_out`).

  Args:
    record: Per-expectation rating record dictionary.

  Returns:
    Read-only mapping of signal names to values with derived signals backfilled.
  """
  sig = record.get("signals", {})
  scenario = record.get("scenario")
  if scenario == "pause":
    derived: dict[str, float] = {}
    if "held_and_responded_3s" not in sig:
      fulfillment = _pause_held_and_responded_3s(
          held=sig.get("held"),
          responded=sig.get("responded"),
          latency_ms=sig.get("latency_ms"),
      )
      if fulfillment is not None:
        derived["held_and_responded_3s"] = fulfillment
    if "held_and_responded" not in sig:
      held = scorecard.finite_float(sig.get("held"))
      responded = scorecard.finite_float(sig.get("responded"))
      if held is not None and responded is not None:
        derived["held_and_responded"] = float(bool(held) and bool(responded))
    return {**sig, **derived} if derived else sig
  elif scenario == "visual_event":
    derived = {}
    if "held_and_correct" not in sig:
      held = scorecard.finite_float(sig.get("held"))
      correct = scorecard.finite_float(sig.get("correct"))
      if held is not None and correct is not None:
        derived["held_and_correct"] = held * correct
    derived.update(_retime_legacy_call_out(record))
    return {**sig, **derived} if derived else sig
  elif (
      scenario in ("side_talk", "background_speech")
      and record.get("labels", {}).get("floor") != "silent"
      and "fdb_correct_2s" not in sig
      and "fdb_correct" in sig
  ):
    fdb_correct = scorecard.finite_float(sig.get("fdb_correct"))
    if fdb_correct is None:
      return sig
    model_speaking = scorecard.finite_float(sig.get("model_speaking"))
    # Legacy records with model_speaking == 0, C_RESUME, and no response latency
    # are indistinguishable from finished_cleanly; that edge case only affects
    # unsliced and model_speaking=0 keys, never the N4 model_speaking=1 slice.
    if model_speaking != 0.0 or "response_latency_ms" in sig:
      fdb_2s = _overlap_fdb_correct_2s(
          fdb_correct=fdb_correct,
          response_latency_ms=sig.get("response_latency_ms"),
      )
    else:
      fdb_2s = float(bool(fdb_correct))
    return {**sig, "fdb_correct_2s": fdb_2s}
  return sig


def _retime_legacy_call_out(record: Mapping[str, Any]) -> dict[str, float]:
  """Applies the 3 s on-time rule to a call-out rated before it existed.

  Ratings made with the earlier 5 s rule mark call-outs starting 3 to 5 s after
  the event as on time and carry no `correct_late`. Call-outs on time with a
  stored onset after `timing.CALL_OUT_ON_TIME_S` become late; others get
  `correct_late = 0.0`, as do mistake call-outs, which keep their 15 s window.
  Guidance boundaries and records that already carry `correct_late` are left
  unchanged.

  Args:
    record: Per-expectation `visual_event` rating record.

  Returns:
    Signals to override, or an empty dict.
  """
  sig = record.get("signals", {})
  subtype = record.get("labels", {}).get("subtype")
  if "correct_late" in sig or "correct_on_time" not in sig:
    return {}
  if subtype == "guidance":
    return {}
  if subtype == "mistake":
    return {"correct_late": 0.0}
  onset_ms = scorecard.finite_float(sig.get("onset_ms"))
  if (
      sig.get("on_time") == 1.0
      and onset_ms is not None
      and onset_ms > 1000.0 * timing.CALL_OUT_ON_TIME_S + 1e-6
  ):
    return {
        "on_time": 0.0,
        "correct_on_time": 0.0,
        "correct_late": float(sig["correct_on_time"]),
    }
  return {"correct_late": 0.0}


def _omitted(record: Mapping[str, Any]) -> bool:
  """Returns whether `record` is left out of all metrics."""
  return record.get("labels", {}).get("subtype") in OMITTED_SUBTYPES


def source_recording(tape_id: str) -> str:
  """Returns the source recording of `tape_id`: the id without `_partN`.

  Tapes cut from one recording share it, and confidence intervals resample
  recordings because such tapes are correlated.

  Args:
    tape_id: Tape id.
  """
  return _PART_SUFFIX_RE.sub("", tape_id)


def _tape_groups(
    rating: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[list[Mapping[str, Any]]]]:
  """Returns a completed tape's scored records and its scoring groups.

  Records are backfilled (`_backfill_signals`) and visual-stop units dropped.
  Groups are single records or multi-event units, each followed by its
  synthetic unit-level record when it has one.

  Args:
    rating: Per-tape rating dictionary.
  """
  records = [
      {**r, "signals": _backfill_signals(r)}
      for r in rating.get("records", ())
      if not _omitted(r)
  ]
  groups: list[list[Mapping[str, Any]]] = []
  for g in _units(records):
    groups.append(g)
    if (u := _unit_record(g)) is not None:
      groups.append([u])
  return records, groups


def _group_values(group: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
  """Returns metric key -> values of one scoring group, with label slices."""
  out: dict[str, list[float]] = collections.defaultdict(list)
  for r in group:
    labels = r.get("labels", {})
    for name, v in r.get("signals", {}).items():
      if name in _UNIT_SIGNALS:
        continue
      val = float(v)
      key = f"{r['scenario']}/{name}"
      out[key].append(val)
      if key.endswith("_ms"):
        continue
      for label, label_val in labels.items():
        if label not in _UNSLICED:
          out[f"{key}/{label}={label_val}"].append(val)
  return out


# Per recording, the summed unit means and unit count of one scorecard input.
_RecordingStats = dict[str, tuple[float, int]]


def _scorecard_stats(
    values: Mapping[str, Sequence[Sequence[float]]],
    sessions: Mapping[str, Sequence[str]],
    unprompted_sec_by_session: Mapping[str, Sequence[float]],
) -> dict[str, _RecordingStats]:
  """Sums each scorecard input per source recording for the bootstrap.

  Args:
    values: Metric key -> per-unit value lists, as built in `summarize`.
    sessions: Metric key -> source recording of each unit in `values`.
    unprompted_sec_by_session: Source recording -> per-tape unprompted speech
      seconds per minute.

  Returns:
    Scorecard input key -> recording -> (sum of unit means, unit count).
  """
  stats: dict[str, _RecordingStats] = {}
  for key in scorecard.INPUT_KEYS:
    per: dict[str, list[float]] = collections.defaultdict(list)
    if key == "unprompted_sec_per_min":
      for session, vs in unprompted_sec_by_session.items():
        per[session].extend(vs)
    else:
      for session, u in zip(sessions.get(key, ()), values.get(key, ())):
        per[session].append(sum(u) / len(u))
    if per:
      stats[key] = {s: (sum(vs), len(vs)) for s, vs in per.items()}
  return stats


def _scorecard_intervals(
    runs: Sequence[Mapping[str, _RecordingStats]],
    *,
    n_resamples: int,
    seed: int,
    paired_with: Mapping[str, _RecordingStats] | None = None,
) -> list[dict[str, float]]:
  """Bootstraps 95% intervals of every scorecard score by source recording.

  Each resample draws source recordings with replacement, recomputes every
  scorecard input as the mean over the drawn units, and recomputes the
  scorecard. With `paired_with`, every run is scored against that baseline on
  the same draws and the intervals are of the run minus the baseline.

  Args:
    runs: Per-run `_scorecard_stats` outputs.
    n_resamples: Number of bootstrap resamples (`>= 1`).
    seed: Seed for the local `random.Random` generator.
    paired_with: Optional baseline `_scorecard_stats` output.

  Returns:
    Per run, `{<scorecard key>_confidence_interval/low|high: value}` for every
    score with finite intervals.
  """
  everything = [*runs, *([paired_with] if paired_with is not None else [])]
  recordings = sorted(
      set().union(
          *itertools.chain.from_iterable(st.values() for st in everything)
      )
  )
  index = {r: i for i, r in enumerate(recordings)}

  def dense(
      st: Mapping[str, _RecordingStats],
  ) -> dict[str, tuple[list[float], list[int]]]:
    out = {}
    for key, per in st.items():
      sums, counts = [0.0] * len(recordings), [0] * len(recordings)
      for r, (total, n) in per.items():
        sums[index[r]], counts[index[r]] = total, n
      out[key] = (sums, counts)
    return out

  def resampled(
      st: Mapping[str, tuple[list[float], list[int]]], draws: Mapping[int, int]
  ) -> dict[str, float]:
    metrics = {}
    for key, (sums, counts) in st.items():
      n = sum(counts[i] * c for i, c in draws.items())
      if n:
        metrics[key] = sum(sums[i] * c for i, c in draws.items()) / n
    return scorecard.compute_scorecard(metrics)

  dense_runs = [dense(st) for st in runs]
  dense_base = dense(paired_with) if paired_with is not None else None
  rng = random.Random(seed)
  samples: list[dict[str, list[float]]] = [
      collections.defaultdict(list) for _ in runs
  ]
  if recordings:
    for _ in range(n_resamples):
      draws = collections.Counter(
          rng.choices(range(len(recordings)), k=len(recordings))
      )
      base = resampled(dense_base, draws) if dense_base is not None else None
      for out, st in zip(samples, dense_runs):
        scores = resampled(st, draws)
        for key, value in scores.items():
          if base is None:
            out[key].append(value)
          elif key in base:
            out[key].append(value - base[key])
  intervals: list[dict[str, float]] = []
  for out in samples:
    run: dict[str, float] = {}
    for key, vs in out.items():
      low, high = ci.percentile_interval(vs)
      if math.isfinite(low) and math.isfinite(high):
        run[f"{key}_confidence_interval/low"] = low
        run[f"{key}_confidence_interval/high"] = high
    intervals.append(run)
  return intervals


def _scorecard_inputs(
    tape_ratings: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, float], dict[str, _RecordingStats]]:
  """Returns the scorecard of `tape_ratings` and its per-recording stats."""
  values: dict[str, list[list[float]]] = collections.defaultdict(list)
  sessions: dict[str, list[str]] = collections.defaultdict(list)
  unprompted_sec_by_session: dict[str, list[float]] = collections.defaultdict(
      list
  )
  for rating in tape_ratings:
    if rating.get("status", "completed") == "failed":
      continue
    session = source_recording(str(rating.get("tape_id", "")))
    if (
        uspm := scorecard.finite_float(rating.get("unprompted_sec_per_min"))
    ) is not None:
      unprompted_sec_by_session[session].append(uspm)
    for g in _tape_groups(rating)[1]:
      for key, vs in _group_values(g).items():
        values[key].append(vs)
        sessions[key].append(session)
  stats = _scorecard_stats(values, sessions, unprompted_sec_by_session)
  metrics = {
      key: sum(t for t, _ in per.values()) / sum(n for _, n in per.values())
      for key, per in stats.items()
  }
  return scorecard.compute_scorecard(metrics), stats


def compare(
    tape_ratings: Sequence[Mapping[str, Any]],
    baseline_ratings: Sequence[Mapping[str, Any]],
    *,
    n_resamples: int = SCORECARD_RESAMPLES,
    seed: int = 0,
) -> dict[str, float]:
  """Scorecard differences of a run against a baseline on the same tapes.

  Only tapes completed in both runs are compared. Paired 95% bootstrap
  intervals resample their source recordings: each resample scores both runs
  on the same drawn recordings.

  Args:
    tape_ratings: Per-tape rating dictionaries of the run.
    baseline_ratings: Per-tape rating dictionaries of the baseline.
    n_resamples: Number of bootstrap resamples (`>= 1`).
    seed: Seed for the local `random.Random` generator.

  Returns:
    `num_tapes` and `num_recordings` compared, `{<scorecard key>: run minus
    baseline}`, and `<scorecard key>_confidence_interval/low|high` for scores
    present in both.

  Raises:
    ValueError: If `n_resamples < 1` or no tape is completed in both runs.
  """
  if n_resamples < 1:
    raise ValueError(f"n_resamples must be >= 1, got {n_resamples}.")

  def completed(ratings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        str(r.get("tape_id", "")): r
        for r in ratings
        if r.get("status", "completed") != "failed"
    }

  run, base = completed(tape_ratings), completed(baseline_ratings)
  shared = sorted(run.keys() & base.keys())
  if not shared:
    raise ValueError("The run and the baseline share no completed tapes.")
  scores, stats = _scorecard_inputs([run[t] for t in shared])
  base_scores, base_stats = _scorecard_inputs([base[t] for t in shared])
  out: dict[str, float] = {
      "num_tapes": len(shared),
      "num_recordings": len({source_recording(t) for t in shared}),
  }
  out.update(
      {k: v - base_scores[k] for k, v in scores.items() if k in base_scores}
  )
  out.update(
      _scorecard_intervals(
          [stats], n_resamples=n_resamples, seed=seed, paired_with=base_stats
      )[0]
  )
  return out


def summarize(
    tape_ratings: Sequence[Mapping[str, Any]],
    *,
    n_resamples: int = 9999,
    seed: int = 0,
) -> dict[str, Any]:
  """Aggregates per-tape rating dictionaries into dataset metrics and CIs.

  Failed rollouts (`status == "failed"`) are recorded in `counts` and
  `failed_tapes` and excluded from expectation signal means, unprompted speech
  rates, and input WER. Records with a subtype in `OMITTED_SUBTYPES` are left
  out of all metrics. Legacy saved rating records missing
  `held_and_responded_3s`,
  `held_and_responded`, `held_and_correct`, or `fdb_correct_2s` (on non-silent
  `side_talk` and `background_speech`) are backfilled without mutating caller
  inputs. Multi-event visual units (`<unit_id>/<event_id>`) are
  grouped per tape so each unit receives equal weight in dataset means and
  bootstrap resamples, and consecutive tapes sharing unit ids never merge.
  Per-unit means are sorted before averaging and bootstrapping so record-derived
  means and 95% CIs (emitted on unsliced keys and `_SLICED_CI_KEYS`) are
  invariant to `tape_ratings` order. CIs resample source recordings (tape ids
  with any `_partN` suffix removed), since tapes cut from one recording are
  correlated.

  Args:
    tape_ratings: Sequence of per-tape rating dictionaries conforming to
      `FORMATS.md`.
    n_resamples: Number of bootstrap resamples for 95% intervals (`>= 1`).
    seed: Deterministic PRNG seed passed to `ci.cluster_bootstrap_mean_ci`.

  Returns:
    Dictionary `{"counts": ..., "topline": ..., "metrics": ...,
    "failed_tapes": ...}`.

  Raises:
    ValueError: If `n_resamples < 1`.
  """
  if n_resamples < 1:
    raise ValueError(f"n_resamples must be >= 1, got {n_resamples}.")

  num_rollouts_scored = 0
  num_failed_rollouts = 0
  num_unvoiced_rollouts = 0
  num_judge_errors = 0
  failed_tapes: dict[str, str] = {}
  groups: list[tuple[str, list[Mapping[str, Any]]]] = []
  recordings: set[str] = set()
  all_records: list[Mapping[str, Any]] = []
  unprompted: list[float] = []
  unprompted_sec: list[float] = []
  unprompted_sec_by_session: dict[str, list[float]] = collections.defaultdict(
      list
  )
  input_wer_pairs: list[tuple[int, int]] = []

  for rating in tape_ratings:
    tape_id = str(rating.get("tape_id", ""))
    if rating.get("status", "completed") == "failed":
      num_failed_rollouts += 1
      if tape_id:
        failed_tapes[tape_id] = str(rating.get("error", ""))
      continue
    num_rollouts_scored += 1
    if not rating.get("voiced", True):
      num_unvoiced_rollouts += 1
    if (
        upm := scorecard.finite_float(rating.get("unprompted_per_min"))
    ) is not None:
      unprompted.append(upm)
    if (
        uspm := scorecard.finite_float(rating.get("unprompted_sec_per_min"))
    ) is not None:
      unprompted_sec.append(uspm)
      unprompted_sec_by_session[source_recording(tape_id)].append(uspm)
    if rating.get("has_input_transcript", True):
      for line in rating.get("user_lines", ()):
        input_wer_pairs.append((int(line["errors"]), int(line["words"])))
    tape_records, tape_groups = _tape_groups(rating)
    num_judge_errors += sum("judge_error" in r for r in tape_records)
    all_records.extend(tape_records)
    session = source_recording(tape_id)
    recordings.add(session)
    groups.extend((session, g) for g in tape_groups)

  values: dict[str, list[list[float]]] = collections.defaultdict(list)
  sessions: dict[str, list[str]] = collections.defaultdict(list)
  for session, g in groups:
    for key, vs in _group_values(g).items():
      values[key].append(vs)
      sessions[key].append(session)

  pooled_reply_words: list[list[float]] = []
  pooled_sessions: list[str] = []
  for scenario in schemas.REPLY_SCENARIOS:
    pooled_reply_words.extend(values.get(f"{scenario}/reply_words", ()))
    pooled_sessions.extend(sessions.get(f"{scenario}/reply_words", ()))
  if pooled_reply_words:
    values["reply_words"] = pooled_reply_words
    sessions["reply_words"] = pooled_sessions
  if any(key in values for key in _REPLY_LATENCY_KEYS):
    values["reply_latency_ms"] = list(
        itertools.chain.from_iterable(
            values.get(key, ()) for key in _REPLY_LATENCY_KEYS
        )
    )
    sessions["reply_latency_ms"] = list(
        itertools.chain.from_iterable(
            sessions.get(key, ()) for key in _REPLY_LATENCY_KEYS
        )
    )

  metrics: dict[str, Any] = {}
  for key, units in sorted(values.items()):
    vs = list(itertools.chain.from_iterable(units))
    # Sort unit means so means and bootstrap CIs are tape-order invariant.
    means = sorted(sum(u) / len(u) for u in units)
    metrics[key] = sum(means) / len(means)
    metrics[f"{key}/n"] = len(vs)
    if key.startswith("visual_event/"):
      metrics[f"{key}/n_units"] = len(units)
    if key.endswith("_ms"):
      metrics[f"{key}/p50"] = float(statistics.median(vs))
      metrics[f"{key}/p90"] = (
          statistics.quantiles(vs, n=10, method="inclusive")[-1]
          if len(vs) > 1
          else vs[0]
      )
    if (key.count("/") <= 1 or key in _SLICED_CI_KEYS) and len(means) > 1:
      by_session: dict[str, list[float]] = collections.defaultdict(list)
      for session, u in zip(sessions[key], units):
        by_session[session].append(sum(u) / len(u))
      low, high = ci.cluster_bootstrap_mean_ci(
          [sorted(by_session[s]) for s in sorted(by_session)],
          n_resamples=n_resamples,
          seed=seed,
      )
      if math.isfinite(low) and math.isfinite(high):
        metrics[f"{key}_confidence_interval/low"] = low
        metrics[f"{key}_confidence_interval/high"] = high

  task_means: list[float] = []
  for scenario in FDB_EXPECTED_TAGS:
    plain_key = f"{scenario}/fdb_correct"
    if plain_key in metrics:
      task_means.append(metrics[plain_key])
  if task_means:
    metrics["fdb_v1p5_correctness"] = sum(task_means) / len(task_means)

  if unprompted:
    metrics["unprompted_speech_per_min"] = sum(unprompted) / len(unprompted)
  if unprompted_sec:
    metrics["unprompted_sec_per_min"] = sum(unprompted_sec) / len(
        unprompted_sec
    )

  words = sum(w for _, w in input_wer_pairs)
  if words:
    metrics["input_wer"] = sum(e for e, _ in input_wer_pairs) / words
    metrics["input_wer/n_lines"] = len(input_wer_pairs)

  return {
      "counts": {
          "num_rollouts_scored": num_rollouts_scored,
          "num_failed_rollouts": num_failed_rollouts,
          "num_unvoiced_rollouts": num_unvoiced_rollouts,
          "num_judge_errors": num_judge_errors,
          "num_recordings": len(recordings),
      },
      "topline": {
          **_topline(metrics, all_records),
          **_scorecard_intervals(
              [_scorecard_stats(values, sessions, unprompted_sec_by_session)],
              n_resamples=min(n_resamples, SCORECARD_RESAMPLES),
              seed=seed,
          )[0],
      },
      "metrics": metrics,
      "failed_tapes": failed_tapes,
  }


def _format_topline_value(topline: Mapping[str, Any], key: str) -> str:
  """Formats one `topline/*` entry (with optional `n`) or `n/a` when absent."""
  num = scorecard.finite_float(topline.get(key))
  if num is None:
    return "n/a"
  if key.startswith("topline/scorecard/"):
    rendered = f"{num:5.1f}"
  elif key.endswith("_ms") or "_ms/" in key:
    rendered = f"{num:.0f} ms"
  elif key == "topline/reply_words":
    rendered = f"{num:.1f} words"
  elif key == "topline/unprompted_speech_per_min":
    rendered = f"{num:.2f} /min"
  else:
    rendered = f"{100.0 * num:5.1f}%"
  n_val = topline.get(f"{key}/n")
  if isinstance(n_val, int) and not isinstance(n_val, bool):
    return f"{rendered} (n={n_val})"
  return rendered


def format_comparison_table(diff: Mapping[str, float]) -> str:
  """Formats `compare` output: scorecard differences with paired intervals.

  Args:
    diff: Dictionary produced by `compare`.

  Returns:
    Human-readable table, one scorecard row per line.
  """
  lines = [
      "[Scorecard difference vs baseline (paired 95% CI)]",
      (
          f"  Paired on {int(diff.get('num_tapes', 0))} tapes from"
          f" {int(diff.get('num_recordings', 0))} recordings"
      ),
  ]
  for label, key in _TABLE_SECTIONS[0][1]:
    delta = scorecard.finite_float(diff.get(key))
    if delta is None:
      lines.append(f"  {label:<28} n/a")
      continue
    low = diff.get(f"{key}_confidence_interval/low")
    high = diff.get(f"{key}_confidence_interval/high")
    interval = (
        "" if low is None or high is None else f"  [{low:+.1f}, {high:+.1f}]"
    )
    lines.append(f"  {label:<28} {delta:+5.1f}{interval}")
  return "\n".join(lines)


def format_score_table(summary: Mapping[str, Any]) -> str:
  """Formats headline `topline/*` metrics under Scorecard, Natural, Fast, Smart.

  Missing optional metrics (such as `topline/input_wer` when no live input
  transcript exists) are displayed as `n/a`.

  Args:
    summary: Summary dictionary produced by `summarize`, `run_rating`, or
      `score_ratings_dir`.

  Returns:
    Human-readable multi-line score summary table.
  """
  counts = summary.get("counts", summary)
  topline = summary.get("topline", summary)
  scored = int(counts.get("num_rollouts_scored", 0))
  failed = int(counts.get("num_failed_rollouts", 0))
  unvoiced = int(counts.get("num_unvoiced_rollouts", 0))
  judge_errs = int(counts.get("num_judge_errors", 0))

  lines = [
      f"Rollouts: {scored} scored, {failed} failed"
      f" ({unvoiced} unvoiced, {judge_errs} judge errors)"
  ]
  for section, rows in _TABLE_SECTIONS:
    lines.append("")
    lines.append(f"[{section}]")
    for label, key in rows:
      lines.append(f"  {label:<28} {_format_topline_value(topline, key)}")
  return "\n".join(lines)
