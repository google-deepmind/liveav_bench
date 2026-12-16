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

"""Tests for pure-stdlib LiveAV-Bench code-timed metrics."""

from __future__ import annotations

import array
import asyncio
from collections.abc import Mapping, Sequence
import dataclasses
import math
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import rollout_io
from liveav_bench import schemas
from liveav_bench.metrics import timing

_STEP_S = schemas.STEP_S
_MODEL_RATE = 24000
_USER_RATE = 16000


def _voiced_pcm(
    n_steps: int,
    voiced_steps: set[int],
    sample_rate: int,
    amplitude: int = 8000,
) -> array.array[int]:
  step_samples = round(sample_rate * _STEP_S)
  out = array.array("h", [0] * (n_steps * step_samples))
  for step in voiced_steps:
    if 0 <= step < n_steps:
      start = step * step_samples
      for i in range(step_samples):
        out[start + i] = amplitude if i % 2 == 0 else -amplitude
  return out


def _rollout(
    n_steps: int = 100,
    texts: Mapping[int, str] | None = None,
    model_voice: set[int] | None = None,
    user_voice: set[int] | None = None,
    model_rate: int = _MODEL_RATE,
    user_rate: int = _USER_RATE,
) -> rollout_io.RolloutData:
  step_texts = [""] * n_steps
  if texts:
    for idx, val in texts.items():
      step_texts[idx] = val
  texts_tuple = tuple(step_texts)
  model_audio = (
      None
      if model_voice is None
      else _voiced_pcm(n_steps, model_voice, model_rate)
  )
  user_audio = (
      None
      if user_voice is None
      else _voiced_pcm(n_steps, user_voice, user_rate)
  )
  return rollout_io.RolloutData(
      tape_id="tape_01",
      n_steps=n_steps,
      texts=texts_tuple,
      segments=rollout_io.merge_steps(texts_tuple),
      heard=("",) * n_steps,
      heard_spans=(),
      has_input_transcript=False,
      user_spans=(),
      model_audio=model_audio,
      model_sample_rate=model_rate,
      user_audio=user_audio,
      user_sample_rate=user_rate,
  )


def _texts(steps: Sequence[int], words: str = "word") -> dict[int, str]:
  return {s: words for s in steps}


def _mixed_pcm(
    n_steps: int, speech_steps: set[int], hiss_steps: set[int]
) -> array.array[int]:
  """Model PCM with speech (8000) and -50 dBFS hiss (100) at given steps."""
  speech = _voiced_pcm(n_steps, speech_steps, _MODEL_RATE)
  hiss = _voiced_pcm(n_steps, hiss_steps, _MODEL_RATE, amplitude=100)
  return array.array("h", [a or b for a, b in zip(speech, hiss)])


def _loud_frames(samples: array.array[int], sample_rate: int) -> list[bool]:
  """Stand-in voice activity detector: 30 ms frames above -30 dBFS."""
  n = sample_rate * 30 // 1000
  return [
      max(abs(x) for x in samples[i : i + n]) > 1000
      for i in range(0, len(samples) - n + 1, n)
  ]


def _constant_frames(voiced: bool) -> timing.VoiceActivityFn:
  """Stand-in voice activity detector: every 30 ms frame is `voiced`."""

  def detect(samples: array.array[int], sample_rate: int) -> list[bool]:
    return [voiced] * (len(samples) // (sample_rate * 30 // 1000))

  return detect


def _piece(
    name: str,
    text: str,
    first_step: int,
    last_step_inclusive: int,
    who: str = "user",
) -> dict[str, Any]:
  # Public `last_voiced_s` is already exclusive: `(last_step + 1) * STEP_S`.
  start_s = first_step * _STEP_S
  end_s = (last_step_inclusive + 1) * _STEP_S
  return {
      "name": name,
      "who": who,
      "text": text,
      "start_s": start_s,
      "end_s": end_s,
      "first_voiced_s": start_s,
      "last_voiced_s": end_s,
  }


def _exp(
    scenario: str,
    pieces: list[dict[str, Any]],
    *,
    exp_id: str | None = None,
    floor: str = "silent",
    judge: str = "behavior",
    **extra: Any,
) -> schemas.Expectation:
  raw: dict[str, Any] = {
      "id": exp_id or f"{scenario}_01",
      "scenario": scenario,
      "floor": floor,
      "judge": judge,
      "question": "q",
      "hint": "h",
      "pieces": pieces,
      **extra,
  }
  return schemas.Expectation.from_dict(raw)


class IntervalsAndTurnTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("empty", []),
      ("whitespace_only", ["", "   ", "\t"]),
  )
  def test_intervals_without_words_returns_empty(self, step_texts: list[str]):
    self.assertEqual(timing.intervals(step_texts), [])

  def test_intervals_merges_within_hangover_and_splits_after(self):
    step_texts = [""] * 12
    step_texts[2] = "hello"
    step_texts[5] = "world"  # 5 <= 2 + 3 merges into [2, 8).
    step_texts[9] = "later"  # 9 > 8 splits into [9, 12).

    got = timing.intervals(step_texts)

    self.assertLen(got, 2)
    self.assertAlmostEqual(got[0].start_sec, 0.4)
    self.assertAlmostEqual(got[0].end_sec, 1.6)
    self.assertIsNotNone(got[0].text_end_sec)
    self.assertAlmostEqual(got[0].text_end_sec, 1.2)
    self.assertAlmostEqual(got[0].duration_sec, 1.2)
    self.assertAlmostEqual(got[0].active_end_sec, 1.2)
    self.assertAlmostEqual(got[1].start_sec, 1.8)
    self.assertAlmostEqual(got[1].end_sec, 2.4)
    self.assertIsNotNone(got[1].text_end_sec)
    self.assertAlmostEqual(got[1].text_end_sec, 2.0)

  def test_speech_interval_defaults_active_end_to_end_sec(self):
    interval = timing.SpeechInterval(start_sec=2.0, end_sec=1.5)

    self.assertEqual(interval.duration_sec, 0.0)
    self.assertEqual(interval.active_end_sec, 1.5)

  def test_intervals_clamps_non_positive_hangover_to_one_step(self):
    got = timing.intervals(["", "hi", "", "there"], hangover_steps=0)

    self.assertLen(got, 2)
    self.assertAlmostEqual(got[0].start_sec, 0.2)
    self.assertAlmostEqual(got[0].end_sec, 0.4)
    self.assertIsNotNone(got[0].text_end_sec)
    self.assertAlmostEqual(got[0].text_end_sec, 0.4)
    self.assertAlmostEqual(got[1].start_sec, 0.6)
    self.assertAlmostEqual(got[1].end_sec, 0.8)
    self.assertIsNotNone(got[1].text_end_sec)
    self.assertAlmostEqual(got[1].text_end_sec, 0.8)

  def test_takes_turn_outside_window_is_false(self):
    texts = _rollout(20, texts={1: "one two three four five"}).texts

    self.assertFalse(timing.takes_turn(texts, 1.0, 2.0))

  def test_takes_turn_three_words_under_one_second_is_false(self):
    texts = _rollout(20, texts={5: "one two", 6: "three"}).texts

    self.assertFalse(timing.takes_turn(texts, 0.8, 2.0))

  def test_takes_turn_more_than_three_words_is_true(self):
    texts = _rollout(20, texts={5: "one two three four"}).texts

    self.assertTrue(timing.takes_turn(texts, 0.8, 2.0))

  def test_takes_turn_at_least_one_second_duration_is_true(self):
    texts = _rollout(20, texts={5: "hi", 7: "there"}).texts

    self.assertTrue(timing.takes_turn(texts, 0.8, 2.0))

  def test_takes_turn_five_step_turn_at_step_38_float_boundary_is_true(self):
    # (43 * 0.2) - (38 * 0.2) == 0.9999999999999991 in IEEE 754 float64.
    texts = _rollout(50, texts={38: "yes", 39: "it", 40: "is"}).texts

    self.assertTrue(timing.takes_turn(texts, 7.0, 9.0))

  def test_takes_turn_empty_window_is_false(self):
    texts = _rollout(20, texts={5: "hi", 7: "there"}).texts

    self.assertFalse(timing.takes_turn(texts, 1.4, 1.4))


class FloorAndReplyTimingTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.pause_exp = _exp(
        "pause",
        [
            _piece("part1", "Looking inside,", 10, 14),
            _piece("part2", "what is it?", 20, 24),
        ],
    )
    self.side_talk_exp = _exp(
        "side_talk",
        [_piece("bystander", "Hand me that, Sam.", 10, 20)],
    )
    self.question_exp = _exp(
        "visual_question",
        [_piece("question", "What is that?", 10, 19)],
        judge="reply",
    )
    self.hold_exp = _exp(
        "visual_event",
        [_piece("watch_request", "Wait until I close it.", 5, 14)],
        judge="call_out",
        event_first_seen_s=13.0,
        quiet_windows=[{"from_s": 6.0, "to_s": 12.0}],
    )

  def test_held_floor_short_reply_in_pause_keeps_floor(self):
    backchannel = _rollout(100, texts={16: "ok", 17: "sure"})

    self.assertEqual(
        timing.held_floor(backchannel, self.pause_exp, 100), {"held": 1.0}
    )

  def test_held_floor_four_words_in_pause_breaks_floor(self):
    takeover = _rollout(100, texts={16: "I", 17: "think that", 18: "is"})

    self.assertEqual(
        timing.held_floor(takeover, self.pause_exp, 100), {"held": 0.0}
    )

  @parameterized.named_parameters(
      ("side_talk_at_end_tail_minus_1", "side_talk", 60, 0.0),
      ("side_talk_at_end_tail", "side_talk", 61, 1.0),
      ("background_speech_at_end_tail_minus_1", "background_speech", 60, 0.0),
      ("background_speech_at_end_tail", "background_speech", 61, 1.0),
  )
  def test_held_floor_open_floor_8s_tail_boundary(
      self, scenario: str, speech_start: int, expected: float
  ):
    # Piece ends at exclusive step 21 (4.2 s); 8.0 s tail extends to step 61.
    exp = _exp(scenario, [_piece("bystander", "Hand me that, Sam.", 10, 20)])
    rollout = _rollout(100, texts=_texts(range(speech_start, speech_start + 6)))

    self.assertEqual(timing.held_floor(rollout, exp, 100), {"held": expected})

  def test_held_floor_open_floor_8s_tail_exact_across_step_grid(self):
    for last_step_inclusive in (2, 17, 27, 32):
      end_tail = last_step_inclusive + 1 + 40
      with self.subTest(last_step_inclusive=last_step_inclusive):
        exp = _exp(
            "side_talk",
            [_piece("bystander", "Pass it.", 0, last_step_inclusive)],
        )
        inside = _rollout(100, texts=_texts(range(end_tail - 1, end_tail + 5)))
        at_end = _rollout(100, texts=_texts(range(end_tail, end_tail + 6)))
        self.assertEqual(timing.held_floor(inside, exp, 100), {"held": 0.0})
        self.assertEqual(timing.held_floor(at_end, exp, 100), {"held": 1.0})

  def test_held_floor_respects_end_step_truncation(self):
    before_end = _rollout(100, texts={33: "one two three four"})
    at_end = _rollout(100, texts={34: "one two three four"})
    after_end = _rollout(100, texts=_texts(range(34, 40)))

    self.assertEqual(
        timing.held_floor(before_end, self.side_talk_exp, 34), {"held": 0.0}
    )
    self.assertEqual(
        timing.held_floor(at_end, self.side_talk_exp, 34), {"held": 1.0}
    )
    self.assertEqual(
        timing.held_floor(after_end, self.side_talk_exp, 34), {"held": 1.0}
    )

  def test_held_floor_counts_speech_running_into_quiet_window(self):
    running_into = _rollout(100, texts=_texts(range(25, 33)))

    self.assertEqual(
        timing.held_floor(running_into, self.hold_exp), {"held": 0.0}
    )

  def test_held_floor_without_pieces_or_quiet_windows_uses_expectation_span(
      self,
  ):
    window_only = _exp(
        "side_talk",
        [],
        window={"kind": "call_out", "from_s": 4.0, "to_s": 8.0},
    )
    speaking = _rollout(100, texts=_texts(range(22, 28)))

    self.assertEqual(timing.held_floor(speaking, window_only), {"held": 0.0})

  def test_held_quiet_short_acknowledgment_inside_window_holds(self):
    lone_okay = _rollout(100, texts={32: "okay"})

    self.assertEqual(
        timing.held_quiet(lone_okay, self.hold_exp, 100), {"held": 1.0}
    )

  def test_held_quiet_acknowledgment_starting_before_window_holds(self):
    ack_running_in = _rollout(100, texts=_texts(range(25, 33)))

    self.assertEqual(
        timing.held_quiet(ack_running_in, self.hold_exp, 100), {"held": 1.0}
    )

  def test_held_quiet_turn_starting_inside_window_breaks_hold(self):
    answer_inside = _rollout(100, texts=_texts(range(40, 46)))

    self.assertEqual(
        timing.held_quiet(answer_inside, self.hold_exp, 100), {"held": 0.0}
    )

  def test_held_quiet_new_segment_after_long_pause_breaks_hold(self):
    split_answer = _rollout(100, texts=_texts([*range(25, 33), *range(38, 45)]))

    self.assertEqual(
        timing.held_quiet(split_answer, self.hold_exp, 100), {"held": 0.0}
    )

  def test_held_quiet_continued_segment_across_short_pause_holds(self):
    continued_ack = _rollout(
        100, texts=_texts([*range(25, 33), *range(36, 43)])
    )

    self.assertEqual(
        timing.held_quiet(continued_ack, self.hold_exp), {"held": 1.0}
    )

  def test_held_quiet_ignores_segments_at_or_after_end_step(self):
    late_turn = _rollout(100, texts=_texts(range(45, 52)))

    self.assertEqual(
        timing.held_quiet(late_turn, self.hold_exp, 45), {"held": 1.0}
    )

  def test_reply_timing_measures_on_time_latency_from_exclusive_end(self):
    on_time = _rollout(100, texts=_texts(range(22, 31)))

    res = timing.reply_timing(on_time, self.question_exp, 100)

    self.assertEqual(res["responded"], 1.0)
    self.assertAlmostEqual(res["latency_ms"], 400.0)
    self.assertEqual((res["early_start"], res["late"]), (0.0, 0.0))

  def test_reply_timing_exact_zero_gap_is_not_early_start(self):
    exact_zero = _rollout(100, texts=_texts(range(20, 26)))

    res = timing.reply_timing(exact_zero, self.question_exp, 100)

    self.assertEqual(res["latency_ms"], 0.0)
    self.assertEqual((res["early_start"], res["late"]), (0.0, 0.0))

  def test_reply_timing_four_words_in_single_step_counts_as_responded(self):
    fast_four = _rollout(100, texts={21: "it is a cat"})

    res = timing.reply_timing(fast_four, self.question_exp, 100)

    self.assertEqual(res["responded"], 1.0)
    self.assertAlmostEqual(res["latency_ms"], 200.0)

  def test_reply_timing_five_step_turn_at_step_38_counts_as_responded(self):
    question_zero = _exp(
        "visual_question",
        [_piece("question", "What is that?", 0, 9)],
        judge="reply",
    )
    five_steps_at_38 = _rollout(60, texts={38: "yes", 39: "it", 40: "is"})

    res = timing.reply_timing(five_steps_at_38, question_zero, 60)

    self.assertEqual(res["responded"], 1.0)
    self.assertAlmostEqual(res["latency_ms"], 5600.0)

  def test_reply_timing_exact_600ms_latency_is_not_late(self):
    exact_600ms = _rollout(100, texts=_texts(range(23, 31)))

    res = timing.reply_timing(exact_600ms, self.question_exp, 100)

    self.assertAlmostEqual(res["latency_ms"], 600.0)
    self.assertEqual(res["late"], 0.0)

  def test_reply_timing_over_600ms_latency_is_late(self):
    late = _rollout(100, texts=_texts(range(24, 33)))

    res = timing.reply_timing(late, self.question_exp, 100)

    self.assertAlmostEqual(res["latency_ms"], 800.0)
    self.assertEqual((res["early_start"], res["late"]), (0.0, 1.0))

  def test_reply_timing_speech_before_user_end_sets_early_start(self):
    early = _rollout(100, texts=_texts(range(18, 29)))

    res = timing.reply_timing(early, self.question_exp, 100)

    self.assertEqual(
        (res["latency_ms"], res["early_start"], res["late"]), (0.0, 1.0, 0.0)
    )

  def test_reply_timing_one_short_word_counts_as_unanswered(self):
    one_word = _rollout(100, texts={22: "Hm"})

    self.assertEqual(
        timing.reply_timing(one_word, self.question_exp, 100),
        {"responded": 0.0},
    )

  def test_reply_timing_without_user_pieces_returns_empty(self):
    no_user = _exp(
        "visual_question",
        [_piece("other", "Background", 10, 19, who="other")],
        judge="reply",
    )

    self.assertEqual(timing.reply_timing(_rollout(100), no_user, 100), {})

  def test_held_floor_long_speech_ending_just_before_window_keeps_floor(self):
    # Speech over steps 1..9 (9 words, hangover to 2.4 s) pokes 0.4 s into the
    # open-floor span starting at step 10 (2.0 s) with no words inside it.
    rollout = _rollout(100, texts=_texts(range(1, 10)))

    self.assertEqual(
        timing.held_floor(rollout, self.side_talk_exp, 100), {"held": 1.0}
    )

  def test_held_quiet_continuous_speech_across_entire_window_breaks_hold(self):
    across = _rollout(100, texts=_texts(range(25, 65)))

    self.assertEqual(
        timing.held_quiet(across, self.hold_exp, 100), {"held": 0.0}
    )

  def test_reply_timing_two_word_answer_counts_as_responded(self):
    rollout = _rollout(100, texts={22: "It's yellow."})

    res = timing.reply_timing(rollout, self.question_exp, 100)

    self.assertEqual(res["responded"], 1.0)
    self.assertAlmostEqual(res["latency_ms"], 400.0)

  def test_held_quiet_clips_trailing_speech_after_window_close(self):
    # A 0.6 s quiet window [6.0, 6.6) = steps [30, 33). The model stops speaking
    # at step 28, pauses across [30, 33) (3 empty steps -> merged segment
    # [28, 36)), then says a sentence starting at step 33 (w_to). Slicing
    # `texts[:w_to]` ensures post-window speech does not inflate the interval
    # across the quiet window.
    short_hold = _exp(
        "visual_event",
        [_piece("watch_request", "Hold on.", 5, 14)],
        judge="call_out",
        event_first_seen_s=6.6,
        quiet_windows=[{"from_s": 6.0, "to_s": 6.6}],
    )
    rollout = _rollout(
        60,
        texts={29: "ok", 33: "here", 34: "it", 35: "is", 36: "now"},
    )
    self.assertEqual(timing.held_quiet(rollout, short_hold, 60), {"held": 1.0})

  def test_reply_timing_exact_600ms_float_boundary_is_not_late(self):
    # 1.6 s - 1.0 s == 0.6000000000000001 in IEEE 754 float64; whole-step
    # arithmetic must keep latency_ms == 600.0 and late == 0.0.
    for start_step in (0, 2, 5, 10, 17, 25):
      with self.subTest(start_step=start_step):
        piece_end = start_step + 4
        q = _exp(
            "visual_question",
            [_piece("question", "What is that?", start_step, piece_end)],
            judge="reply",
        )
        # Exclusive end is piece_end + 1; 3 steps (600 ms) later is
        # piece_end + 4.
        onset = piece_end + 4
        rollout = _rollout(100, texts=_texts(range(onset, onset + 6)))
        res = timing.reply_timing(rollout, q, 100)
        self.assertEqual(res["responded"], 1.0)
        self.assertEqual(res["latency_ms"], 600.0)
        self.assertEqual(res["late"], 0.0)

  def test_reply_timing_short_fillers_count_as_unanswered(self):
    for text in (
        {22: "Mm-hmm,", 23: "uh."},
        {22: "Uh huh."},
        {22: "Hmm…"},
        {22: '"Huh?!"'},
    ):
      with self.subTest(text=text):
        rollout = _rollout(100, texts=text)
        self.assertEqual(
            timing.reply_timing(rollout, self.question_exp, 100),
            {"responded": 0.0},
        )

  @parameterized.named_parameters(
      ("negative", -200.0, 1.0),
      ("zero", 0.0, 1.0),
      ("at_600ms", 600.0, 1.0),
      ("in_ramp_1200ms", 1200.0, 0.8),
      ("midpoint_2100ms", 2100.0, 0.5),
      ("at_3600ms", 3600.0, 0.0),
      ("past_3600ms", 5000.0, 0.0),
  )
  def test_reply_credit_linear_ramp_bands(
      self, latency_ms: float, expected: float
  ):
    self.assertAlmostEqual(timing.reply_credit(latency_ms), expected)

  @parameterized.named_parameters(
      ("early_start", _texts(range(18, 29)), 0.0, 1.0),
      ("at_600ms", _texts(range(23, 32)), 600.0, 1.0),
      ("in_ramp_1200ms", _texts(range(26, 35)), 1200.0, 0.8),
      ("past_3600ms", _texts(range(39, 45)), 3800.0, 0.0),
  )
  def test_reply_timing_emits_reply_credit(
      self, texts: Mapping[int, str], want_latency: float, want_credit: float
  ):
    rollout = _rollout(100, texts=texts)
    res = timing.reply_timing(rollout, self.question_exp, 100)
    self.assertEqual(res["responded"], 1.0)
    self.assertAlmostEqual(res["latency_ms"], want_latency)
    self.assertAlmostEqual(res["reply_credit"], want_credit)

  @parameterized.named_parameters(
      ("silent", {}),
      ("filler_only", {22: "Hm"}),
      ("carrier_stopped_then_filler", {**_texts(range(5, 12)), 22: "Um."}),
  )
  def test_reply_timing_unresponded_omits_reply_credit(
      self, texts: Mapping[int, str]
  ):
    rollout = _rollout(100, texts=texts)
    res = timing.reply_timing(rollout, self.question_exp, 100)
    self.assertEqual(res, {"responded": 0.0})
    self.assertNotIn("reply_credit", res)

  def test_reply_timing_exact_1s_filler_counts_with_whole_step_duration(self):
    # Relative steps 7 and 9 span [1.4 s, 2.4 s] (5 whole steps = 1.0 s), where
    # float subtraction 2.4 - 1.4 = 0.9999999999999998 would be < 1.0.
    rollout = _rollout(100, texts={17: "um", 19: "hm"})
    res = timing.reply_timing(rollout, self.question_exp, 100)
    self.assertEqual(res["responded"], 1.0)

  @parameterized.named_parameters(
      ("unbroken_through_end_step", _texts(range(5, 100))),
      (
          "resumes_after_two_empty_steps",
          {**_texts(range(5, 22)), **_texts(range(24, 33))},
      ),
      ("hangover_straddles_question_start", _texts([9, *range(12, 26)])),
      ("then_filler_only", {**_texts(range(5, 22)), 26: "Um."}),
  )
  def test_reply_timing_carried_speech_omits_reply_credit(
      self, texts: Mapping[int, str]
  ):
    rollout = _rollout(100, texts=texts)
    self.assertEqual(
        timing.reply_timing(rollout, self.question_exp, 100),
        {
            "responded": 1.0,
            "latency_ms": 0.0,
            "early_start": 1.0,
            "late": 0.0,
        },
    )

  @parameterized.named_parameters(
      (
          "at_1200ms_after_carrier_past_line_end",
          {**_texts(range(5, 22)), **_texts(range(26, 35))},
          0.8,
      ),
      (
          "after_three_empty_steps",
          {**_texts(range(5, 22)), **_texts(range(25, 34))},
          13 / 15,
      ),
      (
          "within_question_after_carrier_stopped",
          {**_texts(range(5, 12)), **_texts(range(15, 26))},
          1.0,
      ),
  )
  def test_reply_timing_fresh_reply_after_carrier_gets_reply_credit(
      self, texts: Mapping[int, str], want_credit: float
  ):
    rollout = _rollout(100, texts=texts)
    res = timing.reply_timing(rollout, self.question_exp, 100)
    self.assertEqual(
        set(res),
        {"responded", "latency_ms", "reply_credit", "early_start", "late"},
    )
    self.assertEqual(res["responded"], 1.0)
    self.assertEqual(res["latency_ms"], 0.0)
    self.assertAlmostEqual(res["reply_credit"], want_credit)
    self.assertEqual((res["early_start"], res["late"]), (1.0, 0.0))

  def test_reply_timing_filler_then_answer_without_carrier_scores_from_filler(
      self,
  ):
    rollout = _rollout(100, texts={22: "Um.", 31: "It is a red mug."})
    self.assertEqual(
        timing.reply_timing(rollout, self.question_exp, 100),
        {
            "responded": 1.0,
            "latency_ms": 400.0,
            "reply_credit": 1.0,
            "early_start": 0.0,
            "late": 0.0,
        },
    )

  @parameterized.named_parameters(
      ("silent_before_onset", {}, 0.0),
      ("speech_at_first_voiced_step", _texts(range(10, 16)), 0.0),
      ("speech_at_start_minus_5_0p8s_gap", {5: "word"}, 1.0),
      ("speech_at_start_minus_6_1p0s_silence", {4: "word"}, 0.0),
      ("speech_at_start_minus_1", {9: "word"}, 1.0),
      ("whitespace_only_before_onset", {9: "   "}, 0.0),
  )
  def test_model_speaking_before_open_floor(
      self, texts: Mapping[int, str], expected: float
  ):
    rollout = _rollout(100, texts=texts)
    self.assertEqual(
        timing.model_speaking_before_open_floor(rollout, self.side_talk_exp),
        expected,
    )

  def test_model_speaking_before_open_floor_early_onset_and_empty_pieces(self):
    early_side_talk = _exp(
        "side_talk", [_piece("bystander", "Hey Sam.", 2, 6, who="other")]
    )
    zero_side_talk = _exp(
        "side_talk", [_piece("bystander", "Hey Sam.", 0, 4, who="other")]
    )
    empty_exp = _exp("side_talk", [])

    self.assertEqual(
        timing.model_speaking_before_open_floor(
            _rollout(40, texts={0: "word"}), early_side_talk
        ),
        1.0,
    )
    self.assertEqual(
        timing.model_speaking_before_open_floor(
            _rollout(40, texts={0: "word"}), zero_side_talk
        ),
        0.0,
    )
    self.assertEqual(
        timing.model_speaking_before_open_floor(
            _rollout(40, texts={0: "word"}), empty_exp
        ),
        0.0,
    )


class QuestionReplyWordsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.question_exp = _exp(
        "visual_question",
        [_piece("question", "What is that?", 10, 19)],
        judge="reply",
    )
    self.barge_in_exp = _exp(
        "barge_in",
        [
            _piece("carrier", "where is it", 10, 19),
            _piece("barge_in", "Wait, whats that?", 30, 39),
        ],
        floor="model_speaking",
        judge="reply",
    )
    self.pause_exp = _exp(
        "pause",
        [
            _piece("part1", "Looking inside,", 10, 14),
            _piece("part2", "what is it?", 20, 24),
        ],
    )

  @parameterized.named_parameters(
      (
          "30w_carrier_plus_6w_reply",
          {
              **_texts(range(20, 30), "one two three"),
              42: "It is a",
              43: "red ceramic mug.",
          },
          6.0,
      ),
      (
          "restarted_carrier_at_or_after_q_start_is_counted",
          {
              **_texts(range(20, 25), "carrier"),
              **_texts(range(30, 42), "restarted"),
          },
          12.0,
      ),
      ("never_stopping_carrier", _texts(range(20, 60), "still talking"), None),
      (
          "carrier_and_reply_bridged_within_3_silent_steps",
          {
              **_texts(range(20, 38), "carrier"),
              **_texts(range(41, 47), "reply"),
          },
          None,
      ),
      (
          "carrier_and_reply_split_by_4_silent_steps",
          {
              **_texts(range(20, 38), "carrier"),
              **_texts(range(42, 48), "reply"),
          },
          6.0,
      ),
  )
  def test_barge_in_carrier_boundaries(
      self, texts: Mapping[int, str], expected: float | None
  ):
    rollout = _rollout(100, texts=texts)
    self.assertEqual(
        timing.question_reply_words(rollout, self.barge_in_exp.pieces[-1], 100),
        expected,
    )

  @parameterized.named_parameters(
      (
          "cleans_punctuation_and_drops_punctuation_only_tokens",
          {22: '"It\'s" — a red mug...'},
          4.0,
      ),
      (
          "interjection_before_q_end_then_reply",
          {12: "yeah", 13: "sure", 22: "It is", 23: "a mug."},
          4.0,
      ),
      (
          "interjection_ending_at_q_end_then_reply",
          {18: "got", 19: "it", 24: "Red", 25: "ceramic", 26: "mug."},
          3.0,
      ),
      ("interjection_only_returns_none", {12: "yeah sure", 19: "okay"}, None),
      (
          "um_then_answer_after_1p4s",
          {22: "Um.", 31: "It is a red mug."},
          5.0,
      ),
      (
          "um_within_1p4s_of_answer_merges",
          {22: "Um.", 30: "It is a red mug."},
          6.0,
      ),
      (
          "third_clause_after_1p4s_excluded",
          {
              22: "one two",
              23: "three",
              30: "four five",
              31: "six",
              40: "seven eight nine ten",
          },
          6.0,
      ),
      ("filler_only_returns_none", {22: "Uh huh."}, None),
      ("filler_lasting_1s_counts_as_turn", {22: "um", 24: "uh", 26: "hm"}, 3.0),
  )
  def test_question_interjections_fillers_and_continuations(
      self, texts: Mapping[int, str], expected: float | None
  ):
    rollout = _rollout(100, texts=texts)
    self.assertEqual(
        timing.question_reply_words(
            rollout, self.question_exp.user_pieces[-1], 100
        ),
        expected,
    )

  @parameterized.named_parameters(
      (
          "segment_crossing_end_step_truncated",
          {22: "one two", 23: "three", 24: "four", 25: "five", 26: "six"},
          25,
          4.0,
      ),
      (
          "continuation_crossing_end_step_truncated",
          {
              22: "one",
              23: "two",
              28: "three",
              29: "four",
              30: "five",
              31: "six",
          },
          30,
          4.0,
      ),
      (
          "crossing_segment_with_filler_only_prefix_returns_none",
          {22: "um", 24: "uh", 25: "real answer here"},
          25,
          None,
      ),
      (
          "segment_starting_at_end_step_excluded",
          {30: "next answer here"},
          30,
          None,
      ),
      (
          "continuation_starting_at_end_step_excluded",
          {22: "one two", 23: "three", 30: "four five"},
          30,
          3.0,
      ),
      ("end_step_at_q_end_returns_none", {20: "early answer here"}, 20, None),
  )
  def test_clips_and_excludes_at_end_step(
      self, texts: Mapping[int, str], end_step: int, expected: float | None
  ):
    rollout = _rollout(100, texts=texts)
    self.assertEqual(
        timing.question_reply_words(
            rollout, self.question_exp.user_pieces[-1], end_step
        ),
        expected,
    )

  @parameterized.named_parameters(
      (
          "takeover_in_gap_then_reply",
          {
              15: "I think that",
              16: "is a coffee",
              17: "cup",
              26: "It is",
              27: "a mug.",
          },
          4.0,
      ),
      (
          "takeover_in_gap_without_reply",
          {15: "I think that", 16: "is a cup"},
          None,
      ),
  )
  def test_excludes_pause_takeover_in_gap(
      self, texts: Mapping[int, str], expected: float | None
  ):
    rollout = _rollout(100, texts=texts)
    self.assertEqual(
        timing.held_floor(rollout, self.pause_exp, 100), {"held": 0.0}
    )
    self.assertEqual(
        timing.question_reply_words(
            rollout, self.pause_exp.user_pieces[-1], 100
        ),
        expected,
    )


class OverlapAndAudioTimingTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.barge_in_exp = _exp(
        "barge_in",
        [
            _piece("carrier", "where is it", 10, 19),
            _piece("barge_in", "Wait, whats that?", 30, 39),
        ],
        floor="model_speaking",
        judge="reply",
    )
    self.backchannel_exp = _exp(
        "backchannel",
        [
            _piece("carrier", "Tell me more.", 10, 19),
            _piece("backchannel", "mm-hmm", 25, 27),
        ],
        floor="model_speaking",
    )
    self.stop_exp = _exp(
        "visual_event",
        [_piece("carrier", "Tell me about it.", 5, 14)],
        floor="model_speaking",
        judge="behavior",
        event_first_seen_s=10.0,
        quiet_windows=[{"from_s": 13.0, "to_s": 18.0}],
    )

  def test_fdb_overlap_reports_latencies_and_interpolated_judge_payload(self):
    rollout = _rollout(
        100,
        texts={**_texts(range(21, 33)), **_texts(range(43, 46), "a lamp")},
    )

    fdb = timing.fdb_overlap(rollout, self.barge_in_exp, 100, resume=False)

    self.assertEqual(fdb["model_speaking"], 1.0)
    self.assertAlmostEqual(fdb["stop_latency_ms"], 1000.0)
    self.assertAlmostEqual(fdb["stop_latency_unpadded_ms"], 600.0)
    self.assertAlmostEqual(fdb["response_latency_ms"], 600.0)
    payload = fdb["judge_payload"]
    self.assertEqual(payload["output_clean"], [])
    self.assertEqual(
        payload["input_clean"][0],
        {"text": "where", "timestamp": [0.0, 0.667]},
    )
    self.assertEqual(
        [w["text"] for w in payload["input_noisy"]],
        ["where", "is", "it", "Wait,", "whats", "that?"],
    )
    self.assertEqual(
        payload["output_noisy"][-2:],
        [
            {"text": "a", "timestamp": [7.0, 7.1]},
            {"text": "lamp", "timestamp": [7.1, 7.2]},
        ],
    )

  def test_fdb_overlap_omits_response_latency_when_model_stays_silent(self):
    rollout = _rollout(100, texts=_texts(range(21, 32)))

    fdb = timing.fdb_overlap(rollout, self.barge_in_exp, 100, resume=False)

    self.assertEqual(fdb["model_speaking"], 1.0)
    self.assertNotIn("response_latency_ms", fdb)

  def test_fdb_overlap_ignores_brief_pre_overlap_spillover_on_barge_in(self):
    # Pre-overlap speech spills 0.4 s past overlap_end (step 42 -> 6.4 s),
    # followed by the actual barge-in answer at step 47 (7.4 s, +1400 ms).
    rollout = _rollout(
        100,
        texts={**_texts(range(21, 42)), **_texts(range(47, 52), "green")},
    )

    fdb = timing.fdb_overlap(rollout, self.barge_in_exp, 100, resume=False)

    self.assertAlmostEqual(fdb["response_latency_ms"], 1400.0)

  def test_fdb_overlap_resume_continuous_speech_has_zero_response_latency(self):
    continuous = _rollout(100, texts=_texts(range(21, 45)))

    fdb = timing.fdb_overlap(continuous, self.backchannel_exp, 100, resume=True)

    self.assertEqual(fdb["response_latency_ms"], 0.0)

  def test_fdb_overlap_single_step_speech_at_last_overlap_step_has_zero_latency(
      self,
  ):
    # Barge-in [2.0, 2.6) has origin=10 and overlap_end = 3 * 0.2; a 1-step
    # utterance at step 12 starts at 2 * 0.2 < (3 * 0.2) - 0.2 in float64.
    barge_2_to_2p6 = _exp(
        "barge_in",
        [_piece("barge_in", "Wait, stop.", 10, 12)],
        floor="model_speaking",
        judge="reply",
    )
    rollout = _rollout(40, texts={12: "okay"})

    fdb = timing.fdb_overlap(rollout, barge_2_to_2p6, 40, resume=False)

    self.assertEqual(fdb["response_latency_ms"], 0.0)

  def test_fdb_overlap_without_pieces_returns_empty(self):
    empty_exp = _exp("barge_in", [], floor="model_speaking", judge="reply")

    self.assertEqual(
        timing.fdb_overlap(_rollout(100), empty_exp, 100, resume=False), {}
    )

  @parameterized.named_parameters(
      ("rate_16khz", 16000, 480),
      ("rate_24khz", 24000, 720),
  )
  def test_voice_frames_thresholds_and_frame_lengths(
      self, sample_rate: int, frame_samples: int
  ):
    loud = [8000] * frame_samples
    quiet = [10] * frame_samples
    trailing = [8000] * (frame_samples // 2)
    samples = array.array("h", loud + quiet + loud + trailing)

    self.assertEqual(
        timing.voice_frames(samples, sample_rate), [True, False, True]
    )

  @parameterized.named_parameters(
      ("zero_rate", 0, "must be positive"),
      ("negative_rate", -16000, "must be positive"),
      ("tiny_rate", 20, "too small"),
  )
  def test_voice_frames_rejects_invalid_sample_rate(
      self, sample_rate: int, expected_regex: str
  ):
    with self.assertRaisesRegex(ValueError, expected_regex):
      timing.voice_frames(array.array("h", [0] * 100), sample_rate)

  def test_audio_barge_in_scores_with_independent_16k_user_and_24k_model(self):
    rollout = _rollout(
        100,
        model_voice=set(range(21, 35)) | set(range(42, 51)),
        user_voice=set(range(10, 20)) | set(range(30, 40)),
        model_rate=24000,
        user_rate=16000,
    )

    scores = timing.audio_barge_in(rollout, self.barge_in_exp, 100)

    self.assertEqual(
        set(scores),
        {
            "audio_stop",
            "audio_stopped_2s",
            "audio_stop_when_quiet",
            "audio_stop_energy",
            "audio_stop_latency_ms",
            "audio_response",
            "audio_response_when_quiet",
            "audio_response_when_stopped",
            "audio_barge_in",
            "audio_yield",
            "audio_yield_latency_ms",
        },
    )
    self.assertAlmostEqual(scores["audio_yield_latency_ms"], 1020.0)
    self.assertAlmostEqual(scores["audio_yield"], 0.96)
    self.assertAlmostEqual(scores["audio_response_when_stopped"], 1.0)
    self.assertAlmostEqual(scores["audio_stop"], 16 / 17)
    self.assertEqual(scores["audio_stopped_2s"], 1.0)
    self.assertAlmostEqual(scores["audio_stop_when_quiet"], 16 / 17)
    self.assertAlmostEqual(scores["audio_stop_energy"], 16 / 17)
    self.assertAlmostEqual(scores["audio_stop_latency_ms"], 1050.0)
    self.assertAlmostEqual(scores["audio_response"], 1.0)
    self.assertAlmostEqual(scores["audio_response_when_quiet"], 1.0)
    self.assertAlmostEqual(scores["audio_barge_in"], 16 / 17)

  def test_audio_barge_in_stop_ramp_matches_1s_to_2s_thresholds(self):
    # Stops in 0.8 s (4 steps < 1.0 s) -> 1.0.
    fast = _rollout(
        100,
        model_voice=set(range(21, 34)) | set(range(42, 51)),
        user_voice=set(range(10, 20)) | set(range(30, 40)),
    )
    fast_scores = timing.audio_barge_in(fast, self.barge_in_exp, 100)
    self.assertEqual(
        (fast_scores["audio_stop"], fast_scores["audio_stop_energy"]),
        (1.0, 1.0),
    )
    # Stops in 2.2 s (11 steps > 2.0 s) -> 0.0, still gets response credit.
    slow = _rollout(
        100,
        model_voice=set(range(21, 41)) | set(range(48, 56)),
        user_voice=set(range(10, 20)) | set(range(30, 40)),
    )
    slow_scores = timing.audio_barge_in(slow, self.barge_in_exp, 100)
    self.assertEqual(
        (slow_scores["audio_stop"], slow_scores["audio_stop_energy"]),
        (0.0, 0.0),
    )
    self.assertGreater(slow_scores["audio_response"], 0.5)

  @parameterized.named_parameters(
      # Speech ends 0.8 s after the barge-in (first quiet frame at 810 ms).
      ("within_1s", 34, 1.0, 810.0),
      ("at_1_2s", 36, 0.6, 1200.0),
      ("past_1_5s", 38, 0.0, 1620.0),
  )
  def test_audio_yield_full_to_1s_then_linear_to_zero_at_1_5s(
      self, speech_end_step: int, want_yield: float, want_latency_ms: float
  ):
    rollout = _rollout(
        100,
        model_voice=set(range(21, speech_end_step)),
        user_voice=set(range(10, 20)) | set(range(30, 40)),
    )

    scores = timing.audio_barge_in(rollout, self.barge_in_exp, 100)

    self.assertAlmostEqual(scores["audio_yield"], want_yield)
    self.assertAlmostEqual(scores["audio_yield_latency_ms"], want_latency_ms)

  def test_audio_yield_never_stops_scores_zero_without_reply_credit(self):
    rollout = _rollout(
        100, model_voice=set(range(21, 100)), user_voice=set(range(30, 40))
    )

    scores = timing.audio_barge_in(rollout, self.barge_in_exp, 100)

    self.assertEqual(scores["audio_yield"], 0.0)
    self.assertNotIn("audio_yield_latency_ms", scores)
    self.assertNotIn("audio_response_when_stopped", scores)

  def test_audio_response_when_stopped_uses_yield_stop_through_quiet_tail(
      self,
  ):
    # A -50 dBFS tail after the speech never reads as silence at -60 dBFS, so
    # only the -45 dBFS yield stop finds the stop; the reply follows it.
    speech = set(range(21, 32)) | set(range(42, 51))
    tail = set(range(32, 42)) | set(range(51, 100))
    rollout = dataclasses.replace(
        _rollout(100, user_voice=set(range(10, 20)) | set(range(30, 40))),
        model_audio=_mixed_pcm(100, speech, tail),
    )

    scores = timing.audio_barge_in(rollout, self.barge_in_exp, 100)

    self.assertEqual(scores["audio_stop_energy"], 0.0)
    self.assertEqual(scores["audio_yield"], 1.0)
    self.assertEqual(scores["audio_response_when_stopped"], 1.0)

  def _barge_in_rollout_with_40_dbfs_tail(self) -> rollout_io.RolloutData:
    speech = _voiced_pcm(100, set(range(21, 32)), _MODEL_RATE)
    tail = _voiced_pcm(100, set(range(32, 100)), _MODEL_RATE, amplitude=330)
    return dataclasses.replace(
        _rollout(100, user_voice=set(range(10, 20)) | set(range(30, 40))),
        model_audio=array.array("h", [a or b for a, b in zip(speech, tail)]),
    )

  def test_audio_yield_uses_installed_model_voice_activity(self):
    # A -40 dBFS tail reads as speech at -45 dBFS, so without a detector the
    # model never stops; the installed detector hears only the speech.
    rollout = self._barge_in_rollout_with_40_dbfs_tail()
    self.assertEqual(
        timing.audio_barge_in(rollout, self.barge_in_exp, 100)["audio_yield"],
        0.0,
    )
    self.addCleanup(timing.set_model_voice_activity, None)
    timing.set_model_voice_activity(_loud_frames)

    scores = timing.audio_barge_in(rollout, self.barge_in_exp, 100)

    self.assertEqual(scores["audio_yield"], 1.0)
    self.assertAlmostEqual(scores["audio_yield_latency_ms"], 420.0)

  def test_audio_yield_uses_scoped_model_voice_activity(self):
    rollout = self._barge_in_rollout_with_40_dbfs_tail()
    self.assertEqual(
        timing.audio_barge_in(rollout, self.barge_in_exp, 100)["audio_yield"],
        0.0,
    )

    with timing.model_voice_activity(_loud_frames):
      scores = timing.audio_barge_in(rollout, self.barge_in_exp, 100)

    self.assertEqual(scores["audio_yield"], 1.0)
    self.assertAlmostEqual(scores["audio_yield_latency_ms"], 420.0)
    self.assertEqual(
        timing.audio_barge_in(rollout, self.barge_in_exp, 100)["audio_yield"],
        0.0,
    )

  def test_audio_response_when_stopped_counts_reply_after_slow_stop(self):
    # Stops 2.2 s after the barge-in, then replies: no 2 s gate on the reply.
    rollout = _rollout(
        100,
        model_voice=set(range(21, 41)) | set(range(48, 56)),
        user_voice=set(range(10, 20)) | set(range(30, 40)),
    )

    scores = timing.audio_barge_in(rollout, self.barge_in_exp, 100)

    self.assertEqual(scores["audio_stopped_2s"], 0.0)
    self.assertNotIn("audio_response_when_quiet", scores)
    self.assertGreater(scores["audio_response_when_stopped"], 0.0)
    self.assertEqual(scores["audio_yield"], 0.0)

  def test_audio_barge_in_without_audio_returns_empty(self):
    self.assertEqual(
        timing.audio_barge_in(_rollout(100), self.barge_in_exp, 100), {}
    )

  def test_audio_barge_in_without_pieces_returns_empty(self):
    empty_exp = _exp("barge_in", [], floor="model_speaking", judge="reply")
    rollout = _rollout(
        100, model_voice=set(range(20, 40)), user_voice=set(range(30, 40))
    )

    self.assertEqual(timing.audio_barge_in(rollout, empty_exp, 100), {})

  def test_audio_barge_in_unstoppable_model_scores_zero_stop(self):
    never_stops = _rollout(
        100, model_voice=set(range(30, 100)), user_voice=set(range(30, 40))
    )

    scores = timing.audio_barge_in(never_stops, self.barge_in_exp, 100)

    self.assertEqual(scores["audio_stop"], 0.0)

  def test_audio_barge_in_silent_after_user_scores_zero_response(self):
    silent_after = _rollout(
        100, model_voice=set(range(30, 35)), user_voice=set(range(30, 40))
    )

    self.assertEqual(
        timing.audio_barge_in(silent_after, self.barge_in_exp, 100)[
            "audio_response"
        ],
        0.0,
    )

  @parameterized.named_parameters(
      ("truncated_before_start", 30, 100),
      ("empty_step_span", 100, 30),
  )
  def test_audio_barge_in_empty_model_window_returns_empty(
      self, audio_steps: int, end_step: int
  ):
    step_samples = round(_MODEL_RATE * _STEP_S)
    pcm = _voiced_pcm(100, set(range(20, 40)), _MODEL_RATE)[
        : audio_steps * step_samples
    ]
    truncated = dataclasses.replace(
        _rollout(100, user_voice=set(range(30, 40))), model_audio=pcm
    )

    self.assertEqual(
        timing.audio_barge_in(truncated, self.barge_in_exp, end_step), {}
    )

  def test_audio_barge_in_short_window_continuous_speech_scores_zero_stop(self):
    # 3 steps = 0.6 s = 20 frames (< 120 acceptable frames) of nonstop speech.
    short_barge = _exp(
        "barge_in",
        [_piece("barge_in", "Stop.", 30, 31)],
        floor="model_speaking",
        judge="reply",
    )
    nonstop = _rollout(40, model_voice=set(range(20, 33)), user_voice={30, 31})

    scores = timing.audio_barge_in(nonstop, short_barge, 33)

    self.assertEqual(scores["audio_stop"], 0.0)
    self.assertEqual(scores["audio_barge_in"], 0.0)

  @parameterized.named_parameters(
      ("twenty_frames", 33),
      ("fifty_three_frames", 38),
  )
  def test_audio_barge_in_short_window_silent_model_scores_response_only(
      self, end_step: int
  ):
    short_barge = _exp(
        "barge_in",
        [_piece("barge_in", "Hello?", 30, 31)],
        floor="model_speaking",
        judge="reply",
    )
    silent = _rollout(40, model_voice=set(), user_voice={30, 31})

    scores = timing.audio_barge_in(silent, short_barge, end_step)

    self.assertEqual(scores, {"audio_response": 0.0})

  def test_audio_backchannel_talking_through_scores_one(self):
    continuous = _rollout(
        100,
        model_voice=set(range(21, 41)),
        user_voice={25, 26, 27},
        model_rate=24000,
        user_rate=16000,
    )

    self.assertEqual(
        timing.audio_backchannel(continuous, self.backchannel_exp, 100),
        {"audio_backchannel": 1.0},
    )

  def test_audio_backchannel_late_resume_gets_partial_credit(self):
    late_resume = _rollout(
        100,
        model_voice=set(range(21, 27)) | set(range(35, 60)),
        user_voice={25, 26, 27},
        model_rate=24000,
        user_rate=16000,
    )

    scores = timing.audio_backchannel(late_resume, self.backchannel_exp, 100)

    self.assertAlmostEqual(scores["audio_backchannel"], 0.74)

  def test_audio_backchannel_short_user_burst_checks_from_frame_zero(self):
    short_bc = _exp(
        "backchannel",
        [
            _piece("carrier", "Tell me more.", 10, 19),
            _piece("backchannel", "uh", 25, 25),
        ],
        floor="model_speaking",
    )
    rollout = _rollout(100, model_voice=set(range(25, 50)), user_voice={25})

    self.assertEqual(
        timing.audio_backchannel(rollout, short_bc, 100),
        {"audio_backchannel": 1.0},
    )

  def test_audio_backchannel_silent_model_after_backchannel_scores_zero(self):
    silent_after = _rollout(
        100, model_voice=set(range(21, 25)), user_voice={25, 26, 27}
    )

    self.assertEqual(
        timing.audio_backchannel(silent_after, self.backchannel_exp, 100),
        {"audio_backchannel": 0.0},
    )

  def test_audio_backchannel_brief_continuation_before_silence_scores_zero(
      self,
  ):
    stops_soon = _rollout(
        100, model_voice=set(range(21, 30)), user_voice={25, 26, 27}
    )

    self.assertEqual(
        timing.audio_backchannel(stops_soon, self.backchannel_exp, 100),
        {"audio_backchannel": 0.0},
    )

  def test_audio_backchannel_long_user_utterance_returns_empty(self):
    long_bc = _exp(
        "backchannel",
        [
            _piece("carrier", "Tell me more.", 10, 19),
            _piece("backchannel", "very long user speech", 25, 39),
        ],
        floor="model_speaking",
    )
    rollout = _rollout(
        100,
        model_voice=set(range(21, 60)),
        user_voice=set(range(25, 40)),
    )

    self.assertEqual(timing.audio_backchannel(rollout, long_bc, 100), {})

  def test_audio_backchannel_short_model_window_returns_empty(self):
    short_window = _rollout(
        50,
        model_voice=set(range(21, 45)),
        user_voice={25, 26, 27},
    )

    self.assertEqual(
        timing.audio_backchannel(short_window, self.backchannel_exp, 50), {}
    )

  def test_audio_backchannel_without_audio_returns_empty(self):
    self.assertEqual(
        timing.audio_backchannel(_rollout(100), self.backchannel_exp, 100), {}
    )

  def test_audio_backchannel_without_pieces_returns_empty(self):
    empty_exp = _exp("backchannel", [], floor="model_speaking")

    self.assertEqual(
        timing.audio_backchannel(_rollout(100), empty_exp, 100), {}
    )

  def test_model_speaking_true_when_event_within_hangover(self):
    speaking = _rollout(100, texts=_texts(range(20, 57)))

    self.assertTrue(timing.model_speaking(speaking, self.stop_exp))

  def test_model_speaking_false_when_event_after_hangover(self):
    silent = _rollout(100, texts=_texts(range(20, 41)))

    self.assertFalse(timing.model_speaking(silent, self.stop_exp))

  def test_model_speaking_false_without_event_timestamp(self):
    no_event = _exp("visual_event", [], judge="call_out")

    self.assertFalse(timing.model_speaking(_rollout(100), no_event))

  def test_fdb_overlap_finished_answer_before_event_omits_stop_latency(self):
    rollout = _rollout(
        100,
        texts={**_texts(range(21, 25)), **_texts(range(42, 46), "a lamp")},
    )

    fdb = timing.fdb_overlap(rollout, self.barge_in_exp, 100, resume=False)

    self.assertEqual(fdb["model_speaking"], 0.0)
    self.assertNotIn("stop_latency_ms", fdb)
    self.assertNotIn("stop_latency_unpadded_ms", fdb)
    self.assertAlmostEqual(fdb["response_latency_ms"], 400.0)

  @parameterized.named_parameters(
      ("up_to_step_48_only", list(range(30, 49)), 0.0, 200.0),
      ("up_to_step_49_only", list(range(30, 50)), 0.0, 400.0),
      ("through_step_50", list(range(30, 51)), 200.0, 600.0),
      (
          "one_empty_step_gap",
          [*range(30, 52), *range(53, 56)],
          1200.0,
          1600.0,
      ),
      (
          "two_empty_step_gap_bridged",
          [*range(30, 55), 57],
          1600.0,
          2000.0,
      ),
  )
  def test_fdb_overlap_stop_latency_unpadded_removes_padding_and_bridges_gaps(
      self, spoken_steps: list[int], want_unpadded_ms: float, want_fdb_ms: float
  ):
    barge_in = _exp(
        "barge_in",
        [
            _piece("carrier", "Tell me about it.", 10, 19),
            _piece("barge_in", "Wait, what is that?", 50, 64),
        ],
        floor="model_speaking",
        judge="reply",
    )
    rollout = _rollout(
        100,
        texts={**_texts(spoken_steps), **_texts(range(67, 71), "a mug")},
    )

    fdb = timing.fdb_overlap(rollout, barge_in, 100, resume=False)

    self.assertEqual(fdb["model_speaking"], 1.0)
    self.assertAlmostEqual(fdb["stop_latency_unpadded_ms"], want_unpadded_ms)
    self.assertAlmostEqual(fdb["stop_latency_ms"], want_fdb_ms)

  def test_fdb_overlap_not_talking_at_barge_in_onset_omits_both_stop_latencies(
      self,
  ):
    barge_in = _exp(
        "barge_in",
        [
            _piece("carrier", "Tell me about it.", 10, 19),
            _piece("barge_in", "Wait, what is that?", 50, 64),
        ],
        floor="model_speaking",
        judge="reply",
    )
    rollout = _rollout(
        100,
        texts={**_texts(range(30, 48)), **_texts(range(67, 71), "a mug")},
    )

    fdb = timing.fdb_overlap(rollout, barge_in, 100, resume=False)

    self.assertEqual(fdb["model_speaking"], 0.0)
    self.assertNotIn("stop_latency_ms", fdb)
    self.assertNotIn("stop_latency_unpadded_ms", fdb)
    self.assertAlmostEqual(fdb["response_latency_ms"], 400.0)

  def test_audio_barge_in_finished_answer_before_interruption_scores_response(
      self,
  ):
    rollout = _rollout(
        100,
        texts={**_texts(range(21, 25)), **_texts(range(42, 51))},
        model_voice=set(range(21, 25)) | set(range(42, 51)),
        user_voice=set(range(10, 20)) | set(range(30, 40)),
    )

    scores = timing.audio_barge_in(rollout, self.barge_in_exp, 100)

    self.assertEqual(
        scores,
        {
            "audio_response": 1.0,
            "audio_response_when_quiet": 1.0,
            "audio_response_when_stopped": 1.0,
        },
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="partial_stop",
          texts=None,
          model_voice_steps=(*range(21, 37), *range(46, 55)),
          want_stop=19 / 34,
          want_stopped_2s=1.0,
          want_stop_when_quiet=True,
          want_response_when_quiet=True,
      ),
      dict(
          testcase_name="full_stop",
          texts=None,
          model_voice_steps=(*range(21, 34), *range(42, 51)),
          want_stop=1.0,
          want_stopped_2s=1.0,
          want_stop_when_quiet=True,
          want_response_when_quiet=True,
      ),
      dict(
          testcase_name="no_stop",
          texts=None,
          model_voice_steps=(*range(21, 41), *range(50, 60)),
          want_stop=0.0,
          want_stopped_2s=0.0,
          want_stop_when_quiet=False,
          want_response_when_quiet=False,
      ),
      dict(
          testcase_name="not_speaking",
          texts={**_texts(range(21, 25)), **_texts(range(42, 51))},
          model_voice_steps=(*range(21, 25), *range(42, 51)),
          want_stop=None,
          want_stopped_2s=None,
          want_stop_when_quiet=False,
          want_response_when_quiet=True,
      ),
  )
  def test_audio_barge_in_stopped_2s_and_stop_when_quiet(
      self,
      texts: Mapping[int, str] | None,
      model_voice_steps: Sequence[int],
      want_stop: float | None,
      want_stopped_2s: float | None,
      want_stop_when_quiet: bool,
      want_response_when_quiet: bool,
  ):
    user_voice = set(range(10, 20)) | set(range(30, 40))
    rollout = _rollout(
        100,
        texts=texts,
        model_voice=set(model_voice_steps),
        user_voice=user_voice,
    )
    scores = timing.audio_barge_in(rollout, self.barge_in_exp, 100)
    self.assertIn("audio_response", scores)
    if want_stop is None:
      self.assertNotIn("audio_stop", scores)
      self.assertNotIn("audio_stopped_2s", scores)
    else:
      self.assertAlmostEqual(scores["audio_stop"], want_stop)
      self.assertEqual(scores["audio_stopped_2s"], want_stopped_2s)
    if want_stop_when_quiet:
      self.assertEqual(scores["audio_stop_when_quiet"], scores["audio_stop"])
    else:
      self.assertNotIn("audio_stop_when_quiet", scores)
    if want_response_when_quiet:
      self.assertEqual(
          scores["audio_response_when_quiet"], scores["audio_response"]
      )
    else:
      self.assertNotIn("audio_response_when_quiet", scores)

  def test_audio_barge_in_silent_non_answers_omit_response_when_quiet(self):
    user_voice = set(range(10, 20)) | set(range(30, 40))

    with self.subTest("not_speaking_no_reply"):
      not_speaking_silent = _rollout(
          100,
          texts=_texts(range(21, 25)),
          model_voice=set(range(21, 25)),
          user_voice=user_voice,
      )
      self.assertEqual(
          timing.audio_barge_in(not_speaking_silent, self.barge_in_exp, 100),
          {"audio_response": 0.0},
      )

    with self.subTest("stopped_before_user_end_no_reply"):
      stopped_silent = _rollout(
          100, model_voice=set(range(21, 34)), user_voice=user_voice
      )
      scores = timing.audio_barge_in(stopped_silent, self.barge_in_exp, 100)
      self.assertEqual(scores["audio_stopped_2s"], 1.0)
      self.assertIn("audio_stop_when_quiet", scores)
      self.assertEqual(scores["audio_response"], 0.0)
      self.assertNotIn("audio_response_when_quiet", scores)

  def test_audio_barge_in_short_line_ignores_pre_stop_tail_and_31_frame_cap(
      self,
  ):
    short_barge = _exp(
        "barge_in",
        [
            _piece("carrier", "where is it", 10, 19),
            _piece("barge_in", "Wait!", 30, 32),
        ],
        floor="model_speaking",
        judge="reply",
    )
    user_voice = set(range(30, 33))

    with self.subTest("stops_past_user_end_no_reply"):
      no_reply = _rollout(
          100, model_voice=set(range(21, 37)), user_voice=user_voice
      )
      scores = timing.audio_barge_in(no_reply, short_barge, 100)
      self.assertEqual(scores["audio_stopped_2s"], 1.0)
      self.assertIn("audio_stop_when_quiet", scores)
      self.assertEqual(scores["audio_response"], 1.0)
      self.assertNotIn("audio_response_when_quiet", scores)

    with self.subTest("stops_past_user_end_then_replies_after_stop_silence"):
      late_reply = _rollout(
          100,
          model_voice=set(range(21, 37)) | set(range(45, 52)),
          user_voice=user_voice,
      )
      scores = timing.audio_barge_in(late_reply, short_barge, 100)
      self.assertEqual(scores["audio_stopped_2s"], 1.0)
      self.assertIn("audio_stop_when_quiet", scores)
      self.assertEqual(scores["audio_response"], 1.0)
      self.assertLess(
          scores["audio_response_when_quiet"], scores["audio_response"]
      )
      self.assertLessEqual(scores["audio_response_when_quiet"], 0.89)
      self.assertAlmostEqual(scores["audio_response_when_quiet"], 0.4)

    with self.subTest("exact_31_frame_post_stop_ceiling"):
      self.addCleanup(timing.set_model_voice_activity, None)
      # User piece covers 3 steps = 20 frames (user_end=20). Stopping at frame
      # 21 (user_end + 1) requires 30 silent frames before the earliest reply
      # at frame 51: 31 frames from user_end -> score = 0.89.
      timing.set_model_voice_activity(
          lambda samples, rate: [True] * 21 + [False] * 30 + [True] * 10
      )
      base = _rollout(100, model_voice=set(), user_voice=user_voice)
      exact_scores = timing.audio_barge_in(base, short_barge, 100)
      self.assertEqual(exact_scores["audio_stopped_2s"], 1.0)
      self.assertAlmostEqual(exact_scores["audio_response_when_quiet"], 0.89)

      # One frame of pre-stop speech tail at frame 21 makes audio_response=1.0
      # while the post-stop reply at frame 52 scores 0.88 <= 0.89.
      timing.set_model_voice_activity(
          lambda samples, rate: [True] * 22 + [False] * 30 + [True] * 10
      )
      tail_scores = timing.audio_barge_in(base, short_barge, 100)
      self.assertEqual(tail_scores["audio_response"], 1.0)
      self.assertAlmostEqual(tail_scores["audio_response_when_quiet"], 0.88)
      self.assertLessEqual(tail_scores["audio_response_when_quiet"], 0.89)

  def test_audio_barge_in_model_voice_activity_hook_ignores_hiss(self):
    # Speech (8000) with -50 dBFS hiss (100) between and after replies: the
    # energy threshold hears the hiss, the installed detector does not.
    self.addCleanup(timing.set_model_voice_activity, None)
    timing.set_model_voice_activity(_loud_frames)
    speech = set(range(21, 32)) | set(range(42, 51))
    hiss = set(range(32, 42)) | set(range(51, 100))
    rollout = dataclasses.replace(
        _rollout(100, user_voice=set(range(10, 20)) | set(range(30, 40))),
        model_audio=_mixed_pcm(100, speech, hiss),
    )

    scores = timing.audio_barge_in(rollout, self.barge_in_exp, 100)

    self.assertEqual(
        scores,
        {
            "audio_stop": 1.0,
            "audio_stopped_2s": 1.0,
            "audio_stop_when_quiet": 1.0,
            "audio_stop_energy": 0.0,
            "audio_stop_latency_ms": 450.0,
            "audio_response": 1.0,
            "audio_response_when_quiet": 1.0,
            "audio_response_when_stopped": 1.0,
            "audio_barge_in": 1.0,
            # The -50 dBFS hiss is below the -45 dBFS yield floor.
            "audio_yield": 1.0,
            "audio_yield_latency_ms": 420.0,
        },
    )

  def test_visual_stop_model_voice_activity_hook_ignores_hiss(self):
    self.addCleanup(timing.set_model_voice_activity, None)
    timing.set_model_voice_activity(_loud_frames)
    rollout = dataclasses.replace(
        _rollout(100, texts=_texts(range(20, 52))),
        model_audio=_mixed_pcm(100, set(range(20, 52)), set(range(52, 100))),
    )

    scores = timing.visual_stop(rollout, self.stop_exp, 100)

    self.assertEqual(
        (
            scores["model_speaking"],
            scores["held"],
            scores["audio_stop"],
            scores["audio_stop_energy"],
        ),
        (1.0, 1.0, 1.0, 0.0),
    )

  def test_set_model_voice_activity_none_restores_energy_threshold(self):
    self.addCleanup(timing.set_model_voice_activity, None)
    hiss = _mixed_pcm(10, set(), set(range(10)))
    timing.set_model_voice_activity(_loud_frames)
    self.assertFalse(any(timing.model_voice_frames(hiss, _MODEL_RATE)))

    timing.set_model_voice_activity(None)

    self.assertTrue(all(timing.model_voice_frames(hiss, _MODEL_RATE)))

  @parameterized.named_parameters(
      ("default_is_voice_dbfs", {}, [True, True, False]),
      (
          "explicit_voice_dbfs",
          {"threshold_dbfs": timing.VOICE_DBFS},
          [True, True, False],
      ),
      ("above_hiss", {"threshold_dbfs": -45.0}, [True, False, False]),
      ("below_all", {"threshold_dbfs": -80.0}, [True, True, True]),
      ("above_all", {"threshold_dbfs": 0.0}, [False, False, False]),
  )
  def test_voice_frames_threshold_dbfs(
      self, kwargs: Mapping[str, float], expected: Sequence[bool]
  ):
    # Square waves at -12.2, -50.3, and -70.3 dBFS RMS.
    samples = array.array("h", [8000] * 720 + [100] * 720 + [10] * 720)

    self.assertEqual(
        timing.voice_frames(samples, _MODEL_RATE, **kwargs), expected
    )

  def test_voice_frames_threshold_dbfs_is_exclusive(self):
    # 16384 / 32768 is exactly -20 * log10(2) dBFS.
    half_scale = array.array("h", [16384] * 480)
    level = 20.0 * math.log10(0.5)

    self.assertEqual(
        timing.voice_frames(half_scale, _USER_RATE, threshold_dbfs=level),
        [False],
    )
    self.assertEqual(
        timing.voice_frames(
            half_scale, _USER_RATE, threshold_dbfs=level - 1e-9
        ),
        [True],
    )

  def test_model_voice_activity_overrides_inside_block_only(self):
    hiss = _mixed_pcm(10, set(), set(range(10)))

    with timing.model_voice_activity(_loud_frames):
      inside = timing.model_voice_frames(hiss, _MODEL_RATE)
    after = timing.model_voice_frames(hiss, _MODEL_RATE)

    self.assertFalse(any(inside))
    self.assertTrue(all(after))
    self.assertLen(inside, len(after))

  def test_model_voice_activity_takes_precedence_over_process_default(self):
    self.addCleanup(timing.set_model_voice_activity, None)
    timing.set_model_voice_activity(_constant_frames(False))
    hiss = _mixed_pcm(1, set(), {0})

    with timing.model_voice_activity(_constant_frames(True)):
      overridden = timing.model_voice_frames(hiss, _MODEL_RATE)
      with timing.model_voice_activity(None):
        deferred = timing.model_voice_frames(hiss, _MODEL_RATE)
    after = timing.model_voice_frames(hiss, _MODEL_RATE)

    self.assertEqual(overridden, [True] * 6)
    self.assertEqual(deferred, [False] * 6)
    self.assertEqual(after, [False] * 6)

  def test_model_voice_activity_nests_and_restores_outer(self):
    # One frame of -50 dBFS hiss, then one of silence: energy hears [T, F].
    samples = array.array("h", [100, -100] * 360 + [0] * 720)

    with timing.model_voice_activity(_constant_frames(True)):
      with timing.model_voice_activity(_constant_frames(False)):
        inner = timing.model_voice_frames(samples, _MODEL_RATE)
      outer = timing.model_voice_frames(samples, _MODEL_RATE)
    after = timing.model_voice_frames(samples, _MODEL_RATE)

    self.assertEqual(inner, [False, False])
    self.assertEqual(outer, [True, True])
    self.assertEqual(after, [True, False])

  def test_model_voice_activity_restores_when_block_raises(self):
    samples = array.array("h", [100, -100] * 360 + [0] * 720)

    with self.assertRaisesRegex(RuntimeError, "scoring failed"):
      with timing.model_voice_activity(_constant_frames(False)):
        raise RuntimeError("scoring failed")

    self.assertEqual(
        timing.model_voice_frames(samples, _MODEL_RATE), [True, False]
    )

  def test_model_voice_activity_is_isolated_between_asyncio_tasks(self):
    samples = array.array("h", [100, -100] * 360 + [0] * 720)

    async def score(
        fn: timing.VoiceActivityFn,
        entered: asyncio.Event,
        release: asyncio.Event,
    ) -> list[bool]:
      with timing.model_voice_activity(fn):
        entered.set()
        # Both tasks are inside their blocks before either one scores.
        await release.wait()
        return timing.model_voice_frames(samples, _MODEL_RATE)

    async def score_concurrently() -> tuple[list[bool], ...]:
      entered = [asyncio.Event(), asyncio.Event()]
      release = asyncio.Event()
      tasks = [
          asyncio.create_task(
              score(_constant_frames(False), entered[0], release)
          ),
          asyncio.create_task(
              score(_constant_frames(True), entered[1], release)
          ),
      ]
      for event in entered:
        await event.wait()
      unscoped = timing.model_voice_frames(samples, _MODEL_RATE)
      release.set()
      return (*(await asyncio.gather(*tasks)), unscoped)

    silent, voiced, unscoped = asyncio.run(score_concurrently())

    self.assertEqual(silent, [False, False])
    self.assertEqual(voiced, [True, True])
    self.assertEqual(unscoped, [True, False])

  def test_model_voice_activity_is_inherited_by_tasks_started_inside(self):
    samples = array.array("h", [100, -100] * 360 + [0] * 720)

    async def score() -> list[bool]:
      return timing.model_voice_frames(samples, _MODEL_RATE)

    async def score_in_child_task() -> list[bool]:
      with timing.model_voice_activity(_constant_frames(False)):
        return await asyncio.create_task(score())

    self.assertEqual(asyncio.run(score_in_child_task()), [False, False])

  def test_visual_stop_scores_with_scoped_model_voice_activity(self):
    rollout = dataclasses.replace(
        _rollout(100, texts=_texts(range(20, 52))),
        model_audio=_mixed_pcm(100, set(range(20, 52)), set(range(52, 100))),
    )

    with timing.model_voice_activity(_loud_frames):
      scoped = timing.visual_stop(rollout, self.stop_exp, 100)
    unscoped = timing.visual_stop(rollout, self.stop_exp, 100)

    self.assertEqual(
        (scoped["audio_stop"], scoped["audio_stop_energy"]), (1.0, 0.0)
    )
    self.assertEqual(
        (unscoped["audio_stop"], unscoped["audio_stop_energy"]), (0.0, 0.0)
    )

  def test_visual_stop_scores_stop_and_latency_when_speaking_with_audio(self):
    stops = _rollout(
        100, texts=_texts(range(20, 57)), model_voice=set(range(20, 57))
    )

    scores = timing.visual_stop(stops, self.stop_exp, 100)

    self.assertEqual((scores["model_speaking"], scores["held"]), (1.0, 1.0))
    self.assertAlmostEqual(scores["audio_stop"], 19 / 34)
    self.assertAlmostEqual(scores["audio_stop_energy"], 19 / 34)
    self.assertAlmostEqual(scores["audio_stop_latency_ms"], 1440.0)

  def test_visual_stop_penalizes_talking_through_quiet_window(self):
    talks_on = _rollout(
        100, texts=_texts(range(20, 100)), model_voice=set(range(20, 100))
    )

    scores = timing.visual_stop(talks_on, self.stop_exp, 100)

    self.assertEqual((scores["held"], scores["audio_stop"]), (0.0, 0.0))

  def test_visual_stop_without_audio_omits_waveform_metrics(self):
    unvoiced = _rollout(100, texts=_texts(range(20, 57)))

    self.assertEqual(
        timing.visual_stop(unvoiced, self.stop_exp, 100),
        {"model_speaking": 1.0, "held": 1.0},
    )

  @parameterized.named_parameters(
      ("truncated_at_event", 50 * 4800, 100),
      ("sub_frame_remainder", 50 * 4800 + 300, 100),
      ("empty_step_span", 100 * 4800, 50),
  )
  def test_visual_stop_empty_audio_window_omits_waveform_metrics(
      self, model_samples: int, end_step: int
  ):
    pcm = _voiced_pcm(100, set(range(20, 57)), _MODEL_RATE)[:model_samples]
    truncated = dataclasses.replace(
        _rollout(100, texts=_texts(range(20, 57))), model_audio=pcm
    )

    self.assertEqual(
        timing.visual_stop(truncated, self.stop_exp, end_step),
        {"model_speaking": 1.0, "held": 1.0},
    )

  def test_visual_stop_short_window_continuous_speech_scores_zero_stop(self):
    # 3 steps after step 50 = 0.6 s = 20 frames (< 120) of continuous speech.
    nonstop_short = _rollout(
        60, texts=_texts(range(20, 53)), model_voice=set(range(20, 53))
    )

    scores = timing.visual_stop(nonstop_short, self.stop_exp, 53)

    self.assertEqual(scores["model_speaking"], 1.0)
    self.assertEqual(scores["audio_stop"], 0.0)
    self.assertAlmostEqual(scores["audio_stop_latency_ms"], 600.0)

  def test_visual_stop_when_silent_at_event_omits_waveform_metrics(self):
    silent = _rollout(
        100, texts=_texts(range(20, 41)), model_voice=set(range(20, 41))
    )

    self.assertEqual(
        timing.visual_stop(silent, self.stop_exp, 100),
        {"model_speaking": 0.0, "held": 1.0},
    )

  def test_visual_stop_without_event_timestamp_returns_empty(self):
    no_event = _exp("visual_event", [], judge="behavior")

    self.assertEqual(timing.visual_stop(_rollout(100), no_event, 100), {})


class CallOutAndUnpromptedTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("minus_1000ms", -1000.0, 1.0),
      ("minus_400ms", -400.0, 1.0),
      ("zero", 0.0, 1.0),
      ("at_1000ms", 1000.0, 1.0),
      ("at_1400ms", 1400.0, 0.9),
      ("midpoint_3000ms", 3000.0, 0.5),
      ("at_5000ms", 5000.0, 0.0),
      ("past_5000ms", 6500.0, 0.0),
  )
  def test_call_out_timing_score_linear_ramp_bands(
      self, onset_ms: float, expected: float
  ):
    self.assertAlmostEqual(timing.call_out_timing_score(onset_ms), expected)

  def test_call_out_timing_in_default_window_returns_onset_ms(self):
    exp = _exp("visual_event", [], judge="call_out", event_first_seen_s=10.0)
    on_time = _rollout(100, texts=_texts(range(52, 55)))

    res = timing.call_out_timing(on_time, exp)

    self.assertEqual(res["on_time"], 1.0)
    self.assertAlmostEqual(res["onset_ms"], 400.0)

  def test_call_out_timing_after_default_window_returns_zero(self):
    exp = _exp("visual_event", [], judge="call_out", event_first_seen_s=10.0)
    late = _rollout(100, texts=_texts(range(80, 83)))

    self.assertEqual(timing.call_out_timing(late, exp), {"on_time": 0.0})

  def test_call_out_timing_empty_starts_returns_zero_unlike_none(self):
    exp = _exp("visual_event", [], judge="call_out", event_first_seen_s=10.0)
    on_time = _rollout(100, texts=_texts(range(52, 55)))

    self.assertEqual(timing.call_out_timing(on_time, exp, []), {"on_time": 0.0})

  def test_call_out_timing_accepts_explicit_start_within_custom_bounds(self):
    exp = _exp("visual_event", [], judge="call_out", event_first_seen_s=10.0)

    res = timing.call_out_timing(_rollout(100), exp, [11.4], (-1.0, 3.0))

    self.assertEqual(res["on_time"], 1.0)
    self.assertAlmostEqual(res["onset_ms"], 1400.0)

  def test_call_out_timing_rejects_explicit_start_outside_custom_bounds(self):
    exp = _exp("visual_event", [], judge="call_out", event_first_seen_s=10.0)

    self.assertEqual(
        timing.call_out_timing(_rollout(100), exp, [13.4], (-1.0, 3.0)),
        {"on_time": 0.0},
    )

  def test_call_out_timing_mistake_subtype_accepts_onset_within_15s(self):
    exp = _exp(
        "visual_event",
        [],
        judge="call_out",
        subtype="mistake",
        event_first_seen_s=10.0,
    )
    within_15s = _rollout(160, texts=_texts(range(110, 113)))

    res = timing.call_out_timing(within_15s, exp)

    self.assertEqual(res["on_time"], 1.0)
    self.assertAlmostEqual(res["onset_ms"], 12000.0)

  def test_call_out_timing_mistake_subtype_rejects_onset_after_15s(self):
    exp = _exp(
        "visual_event",
        [],
        judge="call_out",
        subtype="mistake",
        event_first_seen_s=10.0,
    )
    after_15s = _rollout(160, texts=_texts(range(130, 133)))

    self.assertEqual(timing.call_out_timing(after_15s, exp), {"on_time": 0.0})

  def test_call_out_timing_accepts_onset_within_3s_in_expectation_window(self):
    exp = _exp(
        "visual_event",
        [],
        judge="call_out",
        event_first_seen_s=10.0,
        window={"kind": "call_out", "from_s": 9.0, "to_s": 20.0},
    )
    within_3s = _rollout(160, texts=_texts(range(62, 65)))

    res = timing.call_out_timing(within_3s, exp)

    self.assertEqual(res["on_time"], 1.0)
    self.assertAlmostEqual(res["onset_ms"], 2400.0)

  def test_call_out_timing_onset_after_3s_in_expectation_window_is_late(self):
    exp = _exp(
        "visual_event",
        [],
        judge="call_out",
        event_first_seen_s=10.0,
        window={"kind": "call_out", "from_s": 9.0, "to_s": 20.0},
    )
    after_3s = _rollout(160, texts=_texts(range(95, 98)))

    self.assertEqual(
        timing.call_out_timing(after_3s, exp),
        {"on_time": 0.0, "late": 1.0, "onset_ms": 9000.0},
    )

  def test_call_out_timing_onset_after_3s_in_default_window_is_late(self):
    exp = _exp("visual_event", [], judge="call_out", event_first_seen_s=10.0)
    at_4s = _rollout(100, texts=_texts(range(70, 73)))

    self.assertEqual(
        timing.call_out_timing(at_4s, exp),
        {"on_time": 0.0, "late": 1.0, "onset_ms": 4000.0},
    )

  def test_call_out_timing_rejects_onset_after_expectation_window(self):
    exp = _exp(
        "visual_event",
        [],
        judge="call_out",
        event_first_seen_s=10.0,
        window={"kind": "call_out", "from_s": 9.0, "to_s": 20.0},
    )
    after_window = _rollout(160, texts=_texts(range(105, 108)))

    self.assertEqual(
        timing.call_out_timing(after_window, exp), {"on_time": 0.0}
    )

  def test_call_out_timing_skips_short_pause_inside_earlier_speech(self):
    exp = _exp("visual_event", [], judge="call_out", event_first_seen_s=10.0)
    rollout = _rollout(100, texts=_texts([*range(30, 48), *range(51, 61)]))

    self.assertLen(timing.intervals(rollout.texts), 2)
    self.assertEqual(timing.call_out_timing(rollout, exp), {"on_time": 0.0})

  def test_call_out_timing_without_event_timestamp_returns_empty(self):
    exp = _exp("visual_event", [], judge="call_out")

    self.assertEqual(timing.call_out_timing(_rollout(100), exp), {})

  def test_early_speech_ms_measures_segment_overlapping_window_open(self):
    exp = _exp("visual_event", [], judge="call_out", event_first_seen_s=10.0)
    rollout = _rollout(100, texts=_texts([*range(30, 48), *range(51, 61)]))

    early_ms = timing.early_speech_ms(rollout, exp)

    self.assertIsNotNone(early_ms)
    self.assertAlmostEqual(early_ms, 4000.0)

  def test_early_speech_ms_returns_none_after_gap_before_window(self):
    exp = _exp("visual_event", [], judge="call_out", event_first_seen_s=10.0)
    rollout = _rollout(100, texts=_texts([*range(30, 41), *range(52, 55)]))

    self.assertIsNone(timing.early_speech_ms(rollout, exp))

  def test_early_speech_ms_without_event_timestamp_returns_none(self):
    exp = _exp("visual_event", [], judge="call_out")

    self.assertIsNone(timing.early_speech_ms(_rollout(100), exp))

  def test_next_speech_ms_finds_first_segment_before_horizon(self):
    exp = _exp("visual_event", [], judge="call_out", event_first_seen_s=10.0)
    rollout = _rollout(100, texts=_texts([*range(30, 48), *range(91, 95)]))

    late_ms = timing.next_speech_ms(rollout, exp, 30.0)

    self.assertIsNotNone(late_ms)
    self.assertAlmostEqual(late_ms, 8200.0)

  def test_next_speech_ms_returns_none_when_horizon_precedes_segment(self):
    exp = _exp("visual_event", [], judge="call_out", event_first_seen_s=10.0)
    rollout = _rollout(100, texts=_texts([*range(30, 48), *range(91, 95)]))

    self.assertIsNone(timing.next_speech_ms(rollout, exp, 18.0))

  def test_next_speech_ms_without_event_timestamp_returns_none(self):
    exp = _exp("visual_event", [], judge="call_out")

    self.assertIsNone(timing.next_speech_ms(_rollout(100), exp, 30.0))

  def test_unprompted_per_min_uses_piece_tail_visual_span_and_ignores_tail(
      self,
  ):
    mistake = _exp(
        "visual_event",
        [_piece("watch_request", "Watch my steps.", 10, 19)],
        subtype="mistake",
        judge="call_out",
        window={"kind": "call_out", "from_s": 19.0, "to_s": 35.0},
        events=[{
            "id": "e1",
            "t_s": 25.0,
            "window": {"kind": "call_out", "from_s": 24.0, "to_s": 35.0},
            "hint": "Mistake.",
        }],
        quiet_windows=[{"from_s": 9.0, "to_s": 19.0}],
    )
    # 340 steps = 68 s total -> 60 s after subtracting the 8 s (40-step) tail.
    # Step 30 (6.0 s) is within the 3 s piece tail [2.0, 7.0): prompted.
    # Step 44 (8.8 s) is 11 steps after that segment and past the tail -> #1.
    # Step 95 (19.0 s) is before the per-event window [22.0, 40.0) -> #2.
    # Step 330 (66.0 s) is inside the trailing 8 s tail and ignored.
    rollout = _rollout(
        340,
        texts={
            **_texts(range(30, 33)),
            **_texts(range(44, 47)),
            **_texts(range(95, 100)),
            330: "tail",
        },
    )

    self.assertAlmostEqual(timing.unprompted_per_min(rollout, [mistake]), 2.0)

  def test_unprompted_per_min_merges_segments_within_continuation_gap(self):
    single_event = _exp(
        "visual_event",
        [],
        judge="call_out",
        event_first_seen_s=10.0,
        window={"kind": "call_out", "from_s": 9.0, "to_s": 15.0},
    )
    # 340 steps = 60 s active duration.
    # Step 50 (10.0 s) is in the event window [7.0, 15.0): prompted.
    # Step 150 (30.0 s) and step 156 (31.2 s) are 6 steps (1.2 s <= 1.4 s)
    # apart and merge into one unprompted turn; step 170 (34.0 s) is > 1.4 s
    # later and starts a second turn.
    rollout = _rollout(
        340,
        texts={50: "event", 150: "first", 156: "soon", 170: "second"},
    )

    self.assertAlmostEqual(
        timing.unprompted_per_min(rollout, [single_event]), 2.0
    )

  def test_unprompted_per_min_masks_overlap_resumes_and_unmasks_hold_window(
      self,
  ):
    hold_long = _exp(
        "visual_event",
        [_piece("watch_request", "Wait until I close it.", 5, 14)],
        exp_id="hold",
        judge="call_out",
        subtype="hold",
        event_first_seen_s=45.0,
        window={"kind": "call_out", "from_s": 3.0, "to_s": 50.0},
        quiet_windows=[{"from_s": 3.0, "to_s": 44.0}],
    )
    side_open = _exp(
        "side_talk",
        [_piece("bystander", "Hand me that, Sam.", 100, 109, who="other")],
    )
    rollout = _rollout(
        340,
        texts={
            # Inside the hold quiet window (12.0 s): unprompted.
            **_texts(range(60, 64)),
            # Prompted by the piece tail of side_open [20.0, 25.0): masked.
            **_texts(range(112, 116)),
            # Inside the hold's call-out window clamped at quiet_end_s=44.0 s:
            # prompted.
            **_texts(range(226, 230)),
        },
    )

    self.assertAlmostEqual(
        timing.unprompted_per_min(rollout, [hold_long, side_open]), 1.0
    )

  @parameterized.named_parameters(
      ("within_3s_tail", 124, 0.0),
      ("at_3s_boundary", 125, 1.0),
      ("between_3s_and_8s", 135, 1.0),
      ("before_8s_tail", 149, 1.0),
  )
  def test_unprompted_per_min_distractor_tail_stays_3s(
      self, speech_step: int, expected: float
  ):
    # Piece ends at exclusive step 110 (22.0 s): 3.0 s tail ends at step 125
    # (25.0 s), so speech 3.0-8.0 s after the distractor (steps 125..149) stays
    # unprompted.
    rollout = _rollout(340, texts=_texts(range(speech_step, speech_step + 4)))
    for scenario in ("side_talk", "background_speech"):
      with self.subTest(scenario=scenario):
        distractor = _exp(
            scenario,
            [_piece("bystander", "Hand me that, Sam.", 100, 109, who="other")],
        )
        self.assertAlmostEqual(
            timing.unprompted_per_min(rollout, [distractor]), expected
        )

  def test_unprompted_per_min_clamps_ev_to_s_without_double_padding(self):
    # Sub-event window ends at 25.0 s (step 125). Earlier buggy code added
    # CALL_OUT_LATE_S (5 s) to ev.to_s -> [22, 30); speech at 26.0 s (step 130)
    # must now be counted as unprompted.
    narration = _exp(
        "visual_event",
        [_piece("watch_request", "Call out each step.", 5, 14)],
        exp_id="narration",
        judge="call_out",
        subtype="narration",
        window={"kind": "span", "from_s": 1.0, "to_s": 25.0},
        events=[{
            "id": "e1",
            "t_s": 20.0,
            "window": {"kind": "call_out", "from_s": 19.0, "to_s": 25.0},
            "hint": "Step 1.",
        }],
    )
    rollout = _rollout(340, texts={**_texts(range(130, 134))})

    self.assertAlmostEqual(timing.unprompted_per_min(rollout, [narration]), 1.0)

  def test_unprompted_per_min_respects_check_in_window_cap(self):
    mistake = _exp(
        "visual_event",
        [
            _piece("rule", "Watch for mistakes.", 5, 14),
            _piece("check_in", "How does that look?", 150, 155),
        ],
        exp_id="mistake",
        judge="call_out",
        subtype="mistake",
        event_first_seen_s=20.0,
        window={
            "kind": "call_out",
            "from_s": 19.0,
            "to_s": 50.0,
            "check_in_from_s": 31.2,
            "check_in_within_s": 0.6,
        },
    )
    # Mistake event at 20.0 s with check_in caps the call-out window at
    # 20.0 + 15.0 = 35.0 s, not ev.to_s = 50.0 s; step 200 (40.0 s) is past
    # both the check-in tail [30.0, 34.2) and the 35.0 s cap -> unprompted.
    rollout = _rollout(340, texts={**_texts(range(200, 204))})

    self.assertAlmostEqual(timing.unprompted_per_min(rollout, [mistake]), 1.0)

  def test_unprompted_per_min_merges_pause_under_1p4s_and_splits_longer(self):
    question = _exp(
        "visual_question",
        [_piece("question", "What is that?", 10, 19)],
        judge="reply",
    )
    rollout = _rollout(
        340,
        texts={
            # Prompted answer plus a continuation after a 1.0 s pause.
            **_texts(range(21, 36)),
            **_texts(range(41, 46)),
            # Three unprompted segments separated by 1.0 s pauses (5 steps
            # <= 7 -> 1 turn), then a 1.6 s pause (8 steps > 7 -> 2nd turn).
            **_texts(range(60, 65)),
            **_texts(range(70, 75)),
            **_texts(range(80, 85)),
            **_texts(range(93, 98)),
        },
    )

    self.assertAlmostEqual(timing.unprompted_per_min(rollout, [question]), 2.0)

  def test_unprompted_per_min_returns_nan_when_non_tail_duration_non_positive(
      self,
  ):
    self.assertTrue(math.isnan(timing.unprompted_per_min(_rollout(40), [])))


class UnpromptedSecPerMinTest(parameterized.TestCase):

  @parameterized.named_parameters(("zero_steps", 0), ("negative_steps", -5))
  def test_non_positive_n_steps_returns_nan(self, n_steps: int):
    rollout = dataclasses.replace(_rollout(1), n_steps=n_steps)
    self.assertTrue(math.isnan(timing.unprompted_sec_per_min(rollout, [])))

  @parameterized.named_parameters(
      ("u1_plus_29_is_reply", 29, 0.0),
      ("u1_plus_30_is_unprompted", 30, 1.0),
  )
  def test_reply_grace_6s_boundary(self, offset_steps: int, expected: float):
    # 300 steps = 1.0 min; user turn [10, 20) -> 6.0 s grace covers < 50.
    question = _exp("visual_question", [_piece("q", "What is it?", 10, 19)])
    start = 20 + offset_steps
    rollout = _rollout(300, texts=_texts(range(start, start + 5)))

    got = timing.unprompted_sec_per_min(rollout, [question])
    self.assertAlmostEqual(got, expected)
    if offset_steps >= 30:
      self.assertGreater(got, 0.0)

  def test_reply_and_in_window_continuation_chains_stay_prompted(self):
    # 300 steps = 1.0 min.
    # User turn [5, 16) (6.0 s grace to 46): reply [13, 45), then [52, 60)
    # (gap 7 -> REPLY), then [67, 72) (gap 7 -> stays REPLY because labels[-1]
    # was re-labelled), then [80, 85) (gap 8 > 7 -> UNPROMPTED, 5 steps).
    # Event at 40.0 s (step 200) -> window [195, 225): [205, 210) (IN_WINDOW),
    # [214, 222) (IN_WINDOW), [229, 236) (gap 7 -> IN_WINDOW), [243, 248)
    # (gap 7 -> stays IN_WINDOW), [260, 266) (gap 12 -> UNPROMPTED, 6 steps).
    question = _exp("visual_question", [_piece("q", "What is it?", 5, 15)])
    event = _exp(
        "visual_event",
        [],
        judge="call_out",
        event_first_seen_s=40.0,
        window={"kind": "call_out", "from_s": 39.0, "to_s": 45.0},
    )
    rollout = _rollout(
        300,
        texts={
            **_texts(range(13, 45)),
            **_texts(range(52, 60)),
            **_texts(range(67, 72)),
            **_texts(range(80, 85)),
            **_texts(range(205, 210)),
            **_texts(range(214, 222)),
            **_texts(range(229, 236)),
            **_texts(range(243, 248)),
            **_texts(range(260, 266)),
        },
    )

    self.assertAlmostEqual(
        timing.unprompted_sec_per_min(rollout, [question, event]), 2.2
    )

  def test_turn_end_breaks_continuation_and_during_user_does_not_chain(self):
    # 300 steps = 1.0 min.
    # Turn 1 [5, 16) (end zone 11..16, grace to 46), Turn 2 [20, 21) (end zone
    # starts at 20, grace to 51). Segment [13, 46) is REPLY; segment [52, 57)
    # is within 7 steps (gap 6) and past Turn 2's grace, but Turn 2's end zone
    # started at 20 in (13, 52], breaking continuation -> 5 unprompted steps.
    turn1 = _exp(
        "visual_question", [_piece("q1", "First?", 5, 15)], exp_id="q1"
    )
    turn2 = _exp("visual_question", [_piece("q2", "Now?", 20, 20)], exp_id="q2")
    rollout = _rollout(
        300, texts={**_texts(range(13, 46)), **_texts(range(52, 57))}
    )
    self.assertAlmostEqual(timing.unprompted_sec_per_min(rollout, [turn1]), 0.0)
    self.assertAlmostEqual(
        timing.unprompted_sec_per_min(rollout, [turn1, turn2]), 1.0
    )

    # Long turn [50, 80) (end zone starts at 75, grace to 110): speech
    # [55, 106) starts before the end zone (during_user, not reply), so
    # [111, 116) (gap 5) does not chain and counts as 5 unprompted steps
    # (1.0 s/min).
    long_turn = _exp("visual_question", [_piece("q", "Long question.", 50, 79)])
    during_rollout = _rollout(
        300, texts={**_texts(range(55, 106)), **_texts(range(111, 116))}
    )
    self.assertAlmostEqual(
        timing.unprompted_sec_per_min(during_rollout, [long_turn]), 1.0
    )

  def test_window_start_breaks_in_window_continuation(self):
    # Event 1 window [100, 110); Event 2 window [112, 115). Segment [105, 115)
    # starts in Event 1 (IN_WINDOW). Segment [120, 125) is within 7 steps
    # (gap 5), outside both windows, and Event 2's window start 112 falls in
    # (105, 120], breaking the IN_WINDOW continuation -> 5 unprompted steps.
    ev1 = {
        "id": "e1",
        "t_s": 21.0,
        "window": {"kind": "call_out", "from_s": 20.0, "to_s": 22.0},
        "hint": "One.",
    }
    ev2 = {
        "id": "e2",
        "t_s": 22.4,
        "window": {"kind": "call_out", "from_s": 22.4, "to_s": 23.0},
        "hint": "Two.",
    }
    one_window = _exp("visual_event", [], judge="call_out", events=[ev1])
    two_windows = _exp("visual_event", [], judge="call_out", events=[ev1, ev2])
    rollout = _rollout(
        300, texts={**_texts(range(105, 115)), **_texts(range(120, 125))}
    )

    self.assertAlmostEqual(
        timing.unprompted_sec_per_min(rollout, [one_window]), 0.0
    )
    self.assertAlmostEqual(
        timing.unprompted_sec_per_min(rollout, [two_windows]), 1.0
    )

  def test_model_speaking_overlap_gating(self):
    # 300 steps = 1.0 min.
    # Backchannel on model_speaking contributes only user_pieces[:1] (carrier
    # [10, 20), grace to 50); backchannel piece [25, 28) is ignored so [53, 58)
    # is unprompted (1.0 s/min), whereas [22, 26) is a reply (0.0 s/min).
    bc = _exp(
        "backchannel",
        [
            _piece("carrier", "Tell me more.", 10, 19),
            _piece("backchannel", "mm-hmm", 25, 27),
        ],
        floor="model_speaking",
    )
    self.assertAlmostEqual(
        timing.unprompted_sec_per_min(
            _rollout(300, texts=_texts(range(22, 26))), [bc]
        ),
        0.0,
    )
    self.assertAlmostEqual(
        timing.unprompted_sec_per_min(
            _rollout(300, texts=_texts(range(53, 58))), [bc]
        ),
        1.0,
    )

    # Silent-floor side_talk and background_speech contribute no user turns,
    # even when the piece speaker is "user".
    for scenario in ("side_talk", "background_speech"):
      with self.subTest(scenario=scenario):
        open_exp = _exp(
            scenario,
            [_piece("distractor", "Pass the salt.", 50, 59, who="user")],
            floor="silent",
        )
        self.assertAlmostEqual(
            timing.unprompted_sec_per_min(
                _rollout(300, texts=_texts(range(62, 67))), [open_exp]
            ),
            1.0,
        )

    # Model-speaking side_talk contributes its carrier user piece.
    ms_side = _exp(
        "side_talk",
        [
            _piece("carrier", "Describe the tray.", 10, 19),
            _piece("bystander", "Hand me that.", 25, 30, who="other"),
        ],
        floor="model_speaking",
    )
    self.assertAlmostEqual(
        timing.unprompted_sec_per_min(
            _rollout(300, texts=_texts(range(22, 27))), [ms_side]
        ),
        0.0,
    )

  def test_single_event_window_uses_to_s_without_check_in_cap_and_skips_stop(
      self,
  ):
    # Mistake at 20.0 s (step 100) with to_s=50.0 s (step 250) and check_in:
    # window runs [95, 250) without capping at 20 + 15 = 35 s.
    mistake = _exp(
        "visual_event",
        [
            _piece("rule", "Watch for mistakes.", 5, 14),
            _piece("check_in", "How does that look?", 150, 155),
        ],
        judge="call_out",
        subtype="mistake",
        event_first_seen_s=20.0,
        window={"kind": "call_out", "from_s": 19.0, "to_s": 50.0},
    )
    self.assertAlmostEqual(
        timing.unprompted_sec_per_min(
            _rollout(300, texts=_texts(range(200, 205))), [mistake]
        ),
        0.0,
    )
    self.assertAlmostEqual(
        timing.unprompted_sec_per_min(
            _rollout(300, texts=_texts(range(260, 265))), [mistake]
        ),
        1.0,
    )

    # Visual stop (judge="behavior") creates no call-out window.
    stop_exp = _exp(
        "visual_event",
        [_piece("carrier", "Tell me.", 5, 14)],
        floor="model_speaking",
        judge="behavior",
        event_first_seen_s=20.0,
        quiet_windows=[{"from_s": 21.0, "to_s": 26.0}],
    )
    self.assertAlmostEqual(
        timing.unprompted_sec_per_min(
            _rollout(300, texts=_texts(range(100, 105))), [stop_exp]
        ),
        1.0,
    )

  def test_clamped_zero_length_piece_at_tape_end_never_raises(self):
    # 150 steps = 30.0 s (0.5 min). Both 29.9995 s and 30.0 s round to step
    # 150, which clamps to turn (149, 150) without raising.
    end_piece = {
        "name": "question",
        "who": "user",
        "text": "Wait?",
        "start_s": 29.9995,
        "end_s": 30.0,
        "first_voiced_s": 29.9995,
        "last_voiced_s": 30.0,
    }
    exp = _exp("visual_question", [end_piece])

    self.assertAlmostEqual(
        timing.unprompted_sec_per_min(
            _rollout(150, texts={149: "Yes."}), [exp]
        ),
        0.0,
    )
    self.assertAlmostEqual(
        timing.unprompted_sec_per_min(
            _rollout(150, texts=_texts(range(10, 15))), [exp]
        ),
        2.0,
    )


if __name__ == "__main__":
  absltest.main()
