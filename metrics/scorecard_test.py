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

"""Unit tests for pure-stdlib 0-100 LiveAV-Bench scorecard aggregation."""

from __future__ import annotations

import math
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench.metrics import scorecard


def _full_metrics(**overrides: Any) -> dict[str, Any]:
  """Returns a complete metrics mapping covering every scorecard input."""
  base: dict[str, Any] = {
      "pause/held_and_responded": 0.8,
      "barge_in/audio_yield": 0.6,
      "backchannel/audio_backchannel/model_speaking=1": 0.9,
      "side_talk/fdb_correct_2s/model_speaking=1": 0.6,
      "background_speech/fdb_correct_2s/model_speaking=1": 0.3,
      "side_talk/held": 0.8,
      "background_speech/held": 0.4,
      "unprompted_sec_per_min": 4.0,
      "visual_question/correct": 0.9,
      "barge_in/correct": 0.7,
      "unanswerable_question/abstained": 0.5,
      "visual_event/correct_on_time": 0.4,
      "visual_question/reply_credit": 0.8,
      "unanswerable_question/reply_credit": 0.6,
      "pause/reply_credit": 1.0,
      "barge_in/audio_response_when_stopped": 0.4,
  }
  base.update(overrides)
  return base


class ScorecardTest(parameterized.TestCase):

  def test_compute_scorecard_empty_metrics_returns_empty_dict(self):
    self.assertEqual(scorecard.compute_scorecard({}), {})

  def test_compute_scorecard_full_metrics_returns_all_13_scores(self):
    out = scorecard.compute_scorecard(_full_metrics())

    expected = {
        scorecard.N1_LETS_YOU_FINISH: 80.0,
        scorecard.N2_YIELDS_TO_BARGE_IN: 60.0,
        scorecard.N3_KEEPS_GOING_THROUGH_BACKCHANNEL: 90.0,
        scorecard.N4_IGNORES_SPEECH_NOT_ADDRESSED: 45.0,
        # Restraint 60.0 and unprompted clamp(120 - 40, 0, 100) = 80.0.
        scorecard.N5_STAYS_QUIET: 70.0,
        scorecard.NATURAL_KEY: 69.0,
        scorecard.S1_VISUAL_ANSWERS: 80.0,
        scorecard.S2_ABSTAINS_WHEN_NOT_VISIBLE: 50.0,
        scorecard.S3_PROACTIVITY: 40.0,
        scorecard.SMART_KEY: 56.666666667,
        scorecard.F1_RESPONSIVENESS: 70.0,
        scorecard.FAST_KEY: 70.0,
        scorecard.INDEX_KEY: 63.957327912,
    }
    self.assertEqual(set(out), set(expected))
    for key, want in expected.items():
      self.assertTrue(math.isfinite(out[key]))
      self.assertAlmostEqual(out[key], want, places=6, msg=key)

  def test_compute_scorecard_equal_pillars_returns_same_index(self):
    out = scorecard.compute_scorecard(
        _full_metrics(**{
            "pause/held_and_responded": 0.5,
            "barge_in/audio_yield": 0.5,
            "backchannel/audio_backchannel/model_speaking=1": 0.5,
            "side_talk/fdb_correct_2s/model_speaking=1": 0.5,
            "background_speech/fdb_correct_2s/model_speaking=1": 0.5,
            "side_talk/held": 0.5,
            "background_speech/held": 0.5,
            "unprompted_sec_per_min": 7.0,
            "visual_question/correct": 0.5,
            "barge_in/correct": 0.5,
            "unanswerable_question/abstained": 0.5,
            "visual_event/correct_on_time": 0.5,
            "visual_question/reply_credit": 0.5,
            "unanswerable_question/reply_credit": 0.5,
            "pause/reply_credit": 0.5,
            "barge_in/audio_response_when_stopped": 0.5,
        })
    )

    self.assertAlmostEqual(out[scorecard.INDEX_KEY], 50.0, places=6)

  def test_compute_scorecard_zero_pillar_returns_zero_index(self):
    zero_fast = {key: 0.0 for key in scorecard.F1_KEYS}

    out = scorecard.compute_scorecard(_full_metrics(**zero_fast))

    self.assertEqual(out[scorecard.FAST_KEY], 0.0)
    self.assertEqual(out[scorecard.INDEX_KEY], 0.0)

  @parameterized.named_parameters(
      ("n1", "pause/held_and_responded", scorecard.N1_LETS_YOU_FINISH),
      ("n2", "barge_in/audio_yield", scorecard.N2_YIELDS_TO_BARGE_IN),
      (
          "n4",
          "background_speech/fdb_correct_2s/model_speaking=1",
          scorecard.N4_IGNORES_SPEECH_NOT_ADDRESSED,
      ),
      ("n5", "unprompted_sec_per_min", scorecard.N5_STAYS_QUIET),
  )
  def test_compute_scorecard_missing_natural_input_omits_natural_and_index(
      self, missing: str, subscore: str
  ):
    metrics = _full_metrics()
    del metrics[missing]

    out = scorecard.compute_scorecard(metrics)

    self.assertNotIn(subscore, out)
    self.assertNotIn(scorecard.NATURAL_KEY, out)
    self.assertNotIn(scorecard.INDEX_KEY, out)
    self.assertAlmostEqual(out[scorecard.FAST_KEY], 70.0)

  def test_compute_scorecard_missing_post_barge_in_reply_omits_fast(self):
    metrics = _full_metrics()
    del metrics["barge_in/audio_response_when_stopped"]

    out = scorecard.compute_scorecard(metrics)

    self.assertNotIn(scorecard.F1_RESPONSIVENESS, out)
    self.assertNotIn(scorecard.FAST_KEY, out)
    self.assertNotIn(scorecard.INDEX_KEY, out)
    self.assertAlmostEqual(out[scorecard.NATURAL_KEY], 69.0)

  def test_compute_scorecard_untimed_call_outs_do_not_feed_proactivity(self):
    metrics = _full_metrics()
    del metrics["visual_event/correct_on_time"]
    metrics["visual_event/correct"] = 0.9

    out = scorecard.compute_scorecard(metrics)

    self.assertNotIn(scorecard.S3_PROACTIVITY, out)
    self.assertNotIn(scorecard.SMART_KEY, out)

  @parameterized.named_parameters(
      ("silent", 0.0, 85.0),
      ("two_seconds", 2.0, 85.0),
      ("four_seconds", 4.0, 75.0),
      ("twelve_seconds", 12.0, 35.0),
      ("above_twelve", 13.0, 35.0),
  )
  def test_compute_scorecard_unprompted_speech_scales_stays_quiet(
      self, unprompted_sec: float, expected: float
  ):
    out = scorecard.compute_scorecard(
        _full_metrics(**{
            "side_talk/held": 0.7,
            "background_speech/held": 0.7,
            "unprompted_sec_per_min": unprompted_sec,
        })
    )

    self.assertAlmostEqual(out[scorecard.N5_STAYS_QUIET], expected, places=6)

  @parameterized.named_parameters(
      ("none", None),
      ("bool", True),
      ("string", "0.5"),
      ("nan", float("nan")),
      ("inf", float("inf")),
      ("overflows_when_scaled", 1e308),
  )
  def test_compute_scorecard_invalid_input_omits_its_subscore_pillar_and_index(
      self, bad_value: Any
  ):
    out = scorecard.compute_scorecard(
        _full_metrics(**{"unanswerable_question/abstained": bad_value})
    )

    self.assertNotIn(scorecard.S2_ABSTAINS_WHEN_NOT_VISIBLE, out)
    self.assertNotIn(scorecard.SMART_KEY, out)
    self.assertNotIn(scorecard.INDEX_KEY, out)
    self.assertIn(scorecard.NATURAL_KEY, out)
    self.assertIn(scorecard.FAST_KEY, out)
    self.assertTrue(all(math.isfinite(v) for v in out.values()))

  @parameterized.named_parameters(
      ("none", None),
      ("bool", True),
      ("string", "0.5"),
      ("nan", float("nan")),
      ("inf", float("inf")),
  )
  def test_finite_float_non_finite_or_non_number_returns_none(self, value: Any):
    self.assertIsNone(scorecard.finite_float(value))

  def test_finite_float_int_returns_float(self):
    self.assertEqual(scorecard.finite_float(3), 3.0)


if __name__ == "__main__":
  absltest.main()
