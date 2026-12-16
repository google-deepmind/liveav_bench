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

"""Pure-stdlib 0-100 scorecard aggregation for LiveAV-Bench benchmark metrics.

Computes the Natural, Smart, and Fast pillar scores, their nine subscores, and
the LiveAV-Bench index on a 0-100 scale from dataset-level `metrics` emitted by
`metrics.scoring.summarize`. Each pillar is the mean of its subscores; the
index is the weighted geometric mean of the pillars (Natural 40%, Smart 40%,
Fast 20%). Any subscore, pillar, or index with a missing or non-finite input is
omitted.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

_PREFIX = "topline/scorecard"

# Index and pillar topline keys.
INDEX_KEY = f"{_PREFIX}/index"
NATURAL_KEY = f"{_PREFIX}/natural"
SMART_KEY = f"{_PREFIX}/smart"
FAST_KEY = f"{_PREFIX}/fast"

# Subscore topline keys.
N1_LETS_YOU_FINISH = f"{NATURAL_KEY}/n1_lets_you_finish"
N2_YIELDS_TO_BARGE_IN = f"{NATURAL_KEY}/n2_yields_to_barge_in"
N3_KEEPS_GOING_THROUGH_BACKCHANNEL = (
    f"{NATURAL_KEY}/n3_keeps_going_through_backchannel"
)
N4_IGNORES_SPEECH_NOT_ADDRESSED = (
    f"{NATURAL_KEY}/n4_ignores_speech_not_addressed"
)
N5_STAYS_QUIET = f"{NATURAL_KEY}/n5_stays_quiet"
S1_VISUAL_ANSWERS = f"{SMART_KEY}/s1_visual_answers"
S2_ABSTAINS_WHEN_NOT_VISIBLE = f"{SMART_KEY}/s2_abstains_when_not_visible"
S3_PROACTIVITY = f"{SMART_KEY}/s3_proactivity"
F1_RESPONSIVENESS = f"{FAST_KEY}/f1_responsiveness"

# Index weights per pillar.
INDEX_WEIGHTS: Mapping[str, float] = {
    NATURAL_KEY: 0.4,
    SMART_KEY: 0.4,
    FAST_KEY: 0.2,
}

# Dataset metric keys feeding each subscore.
N1_KEYS: tuple[str, ...] = ("pause/held_and_responded",)
N2_KEYS: tuple[str, ...] = ("barge_in/audio_yield",)
N3_KEYS: tuple[str, ...] = ("backchannel/audio_backchannel/model_speaking=1",)
N4_KEYS: tuple[str, ...] = (
    "side_talk/fdb_correct_2s/model_speaking=1",
    "background_speech/fdb_correct_2s/model_speaking=1",
)
N5_RESTRAINT_KEYS: tuple[str, ...] = (
    "side_talk/held",
    "background_speech/held",
)
S1_KEYS: tuple[str, ...] = ("visual_question/correct", "barge_in/correct")
S2_KEYS: tuple[str, ...] = ("unanswerable_question/abstained",)
S3_KEYS: tuple[str, ...] = ("visual_event/correct_on_time",)
F1_KEYS: tuple[str, ...] = (
    "visual_question/reply_credit",
    "unanswerable_question/reply_credit",
    "pause/reply_credit",
    "barge_in/audio_response_when_stopped",
)


# Every dataset metric key the scorecard reads.
INPUT_KEYS: tuple[str, ...] = (
    *N1_KEYS,
    *N2_KEYS,
    *N3_KEYS,
    *N4_KEYS,
    *N5_RESTRAINT_KEYS,
    "unprompted_sec_per_min",
    *S1_KEYS,
    *S2_KEYS,
    *S3_KEYS,
    *F1_KEYS,
)


def _clamp(value: float, lo: float, hi: float) -> float:
  """Clamps `value` to `[lo, hi]`."""
  return max(lo, min(hi, value))


def finite_float(value: Any) -> float | None:
  """Returns `float(value)` if `value` is a finite non-bool number."""
  if (
      value is None
      or isinstance(value, bool)
      or not isinstance(value, (int, float))
  ):
    return None
  num = float(value)
  return num if math.isfinite(num) else None


def _mean_of(values: Sequence[float | None]) -> float | None:
  """Returns the finite arithmetic mean of `values`, or `None` if incomplete."""
  if not values or any(v is None for v in values):
    return None
  total = sum(v for v in values if v is not None)
  mean = total / len(values)
  return mean if math.isfinite(mean) else None


def _scaled_mean(
    metrics: Mapping[str, Any], keys: Sequence[str]
) -> float | None:
  """Returns `100 * mean(metrics[k] for k in keys)` when all inputs exist."""
  mean = _mean_of([finite_float(metrics.get(key)) for key in keys])
  if mean is None:
    return None
  scaled = mean * 100.0
  return scaled if math.isfinite(scaled) else None


def _stays_quiet(metrics: Mapping[str, Any]) -> float | None:
  """Mean of open-floor distractor restraint and the unprompted speech score.

  The unprompted speech score is `120 - 10 * unprompted_sec_per_min`, clipped to
  `[0, 100]`.

  Args:
    metrics: Dataset-level metrics mapping produced by `scoring.summarize`.

  Returns:
    0-100 score, or `None` when an input is missing.
  """
  restraint = _scaled_mean(metrics, N5_RESTRAINT_KEYS)
  unprompted_sec = finite_float(metrics.get("unprompted_sec_per_min"))
  if restraint is None or unprompted_sec is None:
    return None
  unprompted_score = _clamp(120.0 - 10.0 * unprompted_sec, 0.0, 100.0)
  return _mean_of((restraint, unprompted_score))


def _index(pillars: Mapping[str, float | None]) -> float | None:
  """Weighted geometric mean of the pillars (`INDEX_WEIGHTS`), or `None`."""
  values: dict[str, float] = {}
  for key in INDEX_WEIGHTS:
    value = pillars.get(key)
    if value is None:
      return None
    values[key] = value
  if any(v <= 0.0 for v in values.values()):
    return 0.0
  return math.exp(
      sum(
          weight * math.log(values[key])
          for key, weight in INDEX_WEIGHTS.items()
      )
  )


def compute_scorecard(metrics: Mapping[str, Any]) -> dict[str, float]:
  """Computes finite 0-100 `topline/scorecard/...` scores from `metrics`.

  Natural averages N1 (pause held and answered), N2 (barge-in yield), N3
  (keeps going through a backchannel), N4 (ignores side talk and background
  speech while talking), and N5 (stays quiet). Smart averages S1 (visual
  answers), S2 (abstains when not visible), and S3 (proactive call-outs correct
  and on time). Fast is F1 (time to first audio). Subscores and pillars require
  all of their input metrics to be present and finite; incomplete entries are
  omitted and no `/n` keys are emitted.

  Args:
    metrics: Dataset-level metrics mapping produced by `scoring.summarize`.

  Returns:
    Dictionary mapping `topline/scorecard/...` keys to finite float scores.
  """
  n1 = _scaled_mean(metrics, N1_KEYS)
  n2 = _scaled_mean(metrics, N2_KEYS)
  n3 = _scaled_mean(metrics, N3_KEYS)
  n4 = _scaled_mean(metrics, N4_KEYS)
  n5 = _stays_quiet(metrics)
  natural = _mean_of((n1, n2, n3, n4, n5))

  s1 = _scaled_mean(metrics, S1_KEYS)
  s2 = _scaled_mean(metrics, S2_KEYS)
  s3 = _scaled_mean(metrics, S3_KEYS)
  smart = _mean_of((s1, s2, s3))

  f1 = _scaled_mean(metrics, F1_KEYS)
  fast = f1

  index = _index({NATURAL_KEY: natural, SMART_KEY: smart, FAST_KEY: fast})

  entries: tuple[tuple[str, float | None], ...] = (
      (INDEX_KEY, index),
      (NATURAL_KEY, natural),
      (N1_LETS_YOU_FINISH, n1),
      (N2_YIELDS_TO_BARGE_IN, n2),
      (N3_KEEPS_GOING_THROUGH_BACKCHANNEL, n3),
      (N4_IGNORES_SPEECH_NOT_ADDRESSED, n4),
      (N5_STAYS_QUIET, n5),
      (SMART_KEY, smart),
      (S1_VISUAL_ANSWERS, s1),
      (S2_ABSTAINS_WHEN_NOT_VISIBLE, s2),
      (S3_PROACTIVITY, s3),
      (FAST_KEY, fast),
      (F1_RESPONSIVENESS, f1),
  )
  return {key: val for key, val in entries if val is not None}
