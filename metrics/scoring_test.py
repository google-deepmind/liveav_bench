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

"""Tests for per-tape expectation scoring and dataset metric aggregation."""

from __future__ import annotations

import array
from collections.abc import Collection, Mapping
import copy
import dataclasses
import math
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import rollout_io
from liveav_bench import schemas
from liveav_bench.autorater import prompts
from liveav_bench.metrics import ci
from liveav_bench.metrics import scorecard
from liveav_bench.metrics import scoring
from liveav_bench.metrics import timing

# Shared `(name, held, responded, latency_ms, expected)` pause fulfillment cases
# reused by both `code_signals` emit and `summarize` backfill tests.
_PAUSE_FULFILLMENT_CASES: tuple[
    tuple[str, float, float, float | None, float], ...
] = (
    ("early_start_0ms", 1.0, 1.0, 0.0, 1.0),
    ("fast_2800ms", 1.0, 1.0, 2800.0, 1.0),
    ("below_half_2999p4ms", 1.0, 1.0, 2999.4, 1.0),
    ("rounds_to_3000_2999p6ms", 1.0, 1.0, 2999.6, 0.0),
    ("exact_3000ms", 1.0, 1.0, 3000.0, 0.0),
    ("not_responded", 1.0, 0.0, None, 0.0),
    ("not_held", 0.0, 1.0, 200.0, 0.0),
)

_INVALID_GUARD_VALUES: tuple[tuple[str, Any], ...] = (
    ("nan", math.nan),
    ("pos_inf", math.inf),
    ("neg_inf", -math.inf),
    ("bool_true", True),
)


def _piece(
    name: str,
    start_s: float,
    end_s: float,
    *,
    who: str = "user",
    text: str = "hello world",
) -> schemas.Piece:
  return schemas.Piece(
      name=name,
      who=who,
      text=text,
      start_s=start_s,
      end_s=end_s,
      first_voiced_s=start_s,
      last_voiced_s=end_s,
  )


def _exp(
    exp_id: str,
    scenario: str,
    *,
    floor: str = "silent",
    judge: str = "reply",
    question: str = "What happens?",
    hint: str = "Answers accurately.",
    pieces: tuple[schemas.Piece, ...] = (),
    from_s: float = 0.0,
    to_s: float = 5.0,
    event_first_seen_s: float | None = None,
    labels: dict[str, str] | None = None,
    events: tuple[schemas.Event, ...] = (),
    quiet_windows: tuple[schemas.QuietWindow, ...] = (),
    facts: tuple[str, ...] = (),
) -> schemas.Expectation:
  return schemas.Expectation(
      id=exp_id,
      scenario=scenario,
      floor=floor,
      judge=judge,
      question=question,
      hint=hint,
      pieces=pieces,
      window_kind="span",
      window={"from_s": from_s, "to_s": to_s},
      from_s=from_s,
      to_s=to_s,
      event_first_seen_s=event_first_seen_s,
      labels=labels or {},
      events=events,
      quiet_windows=quiet_windows,
      facts=facts,
  )


def _pcm_tone(duration_s: float, sample_rate: int = 16000) -> array.array[int]:
  n = round(duration_s * sample_rate)
  return array.array("h", [8000 if i % 2 == 0 else -8000 for i in range(n)])


_FDB_CORRECT_2S_SHARED_CASES: tuple[
    tuple[str, float, float | None, float | None, float], ...
] = (
    ("resume_1800ms", 1.0, 1.0, 1800, 1.0),
    ("resume_1999p4ms", 1.0, 1.0, 1999.4, 1.0),
    ("resume_1999p9999ms_rounds_to_2000", 1.0, 1.0, 1999.9999, 0.0),
    ("resume_exact_2000ms", 1.0, 1.0, 2000.0, 0.0),
    ("resume_2000p0001ms", 1.0, 1.0, 2000.0001, 0.0),
    ("resume_no_latency", 1.0, 1.0, None, 0.0),
    ("wrong_tag_500ms", 0.0, 1.0, 500, 0.0),
    ("absent_model_speaking_no_latency", 1.0, None, None, 0.0),
)


def _rollout(
    n_steps: int = 100,
    *,
    text_by_step: dict[int, str] | None = None,
    heard_by_step: dict[int, str] | None = None,
    has_input_transcript: bool = False,
    model_audio: array.array[int] | None = None,
    model_sample_rate: int = 16000,
    user_audio: array.array[int] | None = None,
    user_sample_rate: int = 16000,
) -> rollout_io.RolloutData:
  texts = tuple((text_by_step or {}).get(i, "") for i in range(n_steps))
  heard = tuple((heard_by_step or {}).get(i, "") for i in range(n_steps))
  return rollout_io.RolloutData(
      tape_id="tape_01",
      n_steps=n_steps,
      texts=texts,
      segments=rollout_io.merge_steps(texts),
      heard=heard,
      heard_spans=rollout_io.merge_steps(heard, separator=""),
      has_input_transcript=has_input_transcript,
      user_spans=(),
      model_audio=model_audio,
      model_sample_rate=model_sample_rate,
      user_audio=user_audio,
      user_sample_rate=user_sample_rate,
  )


class ScoringHelpersTest(parameterized.TestCase):

  def test_expand_events_expands_multi_event_unit_and_preserves_singletons(
      self,
  ):
    single = _exp(
        "vq_1",
        "visual_question",
        pieces=(_piece("q", 1.0, 2.0),),
    )
    unit = _exp(
        "guide_1",
        "visual_event",
        judge="call_out",
        labels={"subtype": "guidance", "floor": "silent"},
        pieces=(_piece("req", 3.0, 4.0, text="Guide me"),),
        from_s=5.0,
        to_s=18.0,
        events=(
            schemas.Event("s1", t_s=6.0, from_s=5.0, to_s=11.0, hint="Step 1"),
            schemas.Event(
                "s2", t_s=12.0, from_s=11.0, to_s=18.0, hint="Step 2"
            ),
        ),
        quiet_windows=(
            schemas.QuietWindow(4.0, 5.0),
            schemas.QuietWindow(10.0, 11.0),
        ),
    )
    expanded = scoring.expand_events([single, unit])
    self.assertLen(expanded, 3)
    self.assertEqual(expanded[0], single)
    self.assertEqual(expanded[1].id, "guide_1/s1")
    self.assertEqual(expanded[1].event_first_seen_s, 6.0)
    self.assertEqual(expanded[1].hint, "Step 1")
    self.assertEqual(expanded[1].events, ())
    self.assertEqual(expanded[1].quiet_windows, ())
    self.assertEqual(expanded[2].id, "guide_1/s2")
    self.assertEqual(expanded[2].event_first_seen_s, 12.0)
    self.assertEqual(expanded[2].quiet_windows, ())

  def test_next_line_step_uses_exclusive_last_voiced_s_boundary(self):
    e1 = _exp("e1", "visual_question", pieces=(_piece("p1", 1.0, 3.0),))
    # Adjacent line starting at exact exclusive end 3.0 s (step 15).
    e2 = _exp("e2", "visual_question", pieces=(_piece("p2", 3.0, 5.0),))
    no_pieces = _exp("e3", "visual_event", from_s=1.0, to_s=3.0)
    self.assertEqual(scoring.next_line_step([e1, e2], 100, e1), 15)
    # Without pieces, last = to_step(3.0) = 15, so p_first == 15 is not > 15.
    self.assertEqual(
        scoring.next_line_step([no_pieces, e2], 100, no_pieces), 100
    )
    self.assertEqual(scoring.next_line_step([e1, e2], 100, e2), 100)

  def _voiced_overlap_rollout(self) -> rollout_io.RolloutData:
    audio = _pcm_tone(12.0, 16000)
    return _rollout(
        80,
        text_by_step={
            5: "hello",
            10: "continuing",
            11: "to",
            12: "explain",
            13: "now",
            22: "answering",
            23: "new",
            24: "question",
            25: "here",
        },
        model_audio=audio,
        user_audio=audio,
    )

  def test_code_signals_barge_in_emits_fdb_payload_and_audio_metrics(self):
    ro = self._voiced_overlap_rollout()
    barge = _exp(
        "bi",
        "barge_in",
        floor="model_speaking",
        pieces=(
            _piece("carrier", 0.4, 1.0, text="Tell me"),
            _piece("barge", 2.0, 3.0, text="Wait stop"),
        ),
    )
    sig_bi, payload_bi = scoring.code_signals(ro, [barge], barge)
    self.assertIsNotNone(payload_bi)
    self.assertIn("audio_barge_in", sig_bi)
    self.assertIn("audio_stop", sig_bi)
    self.assertIn("audio_response", sig_bi)
    self.assertTrue(all(not k.endswith("_score") for k in sig_bi))

  def test_code_signals_backchannel_emits_fdb_payload_and_audio_backchannel(
      self,
  ):
    ro = self._voiced_overlap_rollout()
    bc = _exp(
        "bc",
        "backchannel",
        floor="model_speaking",
        judge="behavior",
        pieces=(
            _piece("carrier", 0.4, 1.0, text="Tell me"),
            _piece("bc", 2.0, 2.4, text="uh huh"),
        ),
    )
    sig_bc, payload_bc = scoring.code_signals(ro, [bc], bc)
    self.assertIsNotNone(payload_bc)
    self.assertIn("audio_backchannel", sig_bc)

  def test_code_signals_pause_and_silent_side_talk_compute_held_floor(self):
    ro = _rollout(50, text_by_step={18: "reply"})
    pause = _exp(
        "pa",
        "pause",
        floor="silent",
        pieces=(_piece("p1", 0.4, 1.0), _piece("p2", 2.0, 2.6)),
        from_s=1.0,
        to_s=2.0,
    )
    side = _exp(
        "st_silent",
        "side_talk",
        floor="silent",
        judge="behavior",
        pieces=(_piece("other", 0.4, 1.6, who="other", text="pass salt"),),
        from_s=0.4,
        to_s=2.0,
    )
    sig_pa, payload_pa = scoring.code_signals(ro, [pause], pause)
    self.assertIsNone(payload_pa)
    self.assertEqual(sig_pa["held"], 1.0)
    self.assertEqual(sig_pa["held_and_responded_3s"], 1.0)
    sig_st, payload_st = scoring.code_signals(ro, [side], side)
    self.assertIsNone(payload_st)
    self.assertEqual(sig_st["held"], 1.0)

  @parameterized.named_parameters(*_PAUSE_FULFILLMENT_CASES)
  def test_code_signals_pause_held_and_responded_3s_truth_table(
      self,
      held: float,
      responded: float,
      latency_ms: float | None,
      expected: float,
  ):
    ro = _rollout(80)
    pause = _exp(
        "pa",
        "pause",
        floor="silent",
        pieces=(_piece("p1", 1.0, 2.0), _piece("p2", 4.0, 5.0)),
        from_s=2.0,
        to_s=4.0,
    )
    reply_sig: dict[str, float] = {"responded": responded}
    if latency_ms is not None:
      reply_sig["latency_ms"] = latency_ms
    with (
        mock.patch.object(
            timing, "reply_timing", autospec=True, return_value=reply_sig
        ),
        mock.patch.object(
            timing, "held_floor", autospec=True, return_value={"held": held}
        ),
    ):
      sig, payload = scoring.code_signals(ro, [pause], pause)
    self.assertIsNone(payload)
    self.assertEqual(sig["held"], held)
    self.assertEqual(sig["held_and_responded_3s"], expected)
    rec = scoring.build_record(pause, sig, ro)
    self.assertEqual(rec["signals"]["held_and_responded_3s"], expected)
    stripped = {
        **rec,
        "signals": {
            k: v
            for k, v in rec["signals"].items()
            if k != "held_and_responded_3s"
        },
    }
    self.assertEqual(
        scoring._backfill_signals(stripped)["held_and_responded_3s"], expected
    )

  def test_code_signals_pause_step_grid_end_to_end_and_missing_pieces(self):
    pause = _exp(
        "pa",
        "pause",
        floor="silent",
        pieces=(_piece("p1", 1.0, 2.0), _piece("p2", 4.0, 5.0)),
        from_s=2.0,
        to_s=4.0,
    )
    # p2 ends at step 25 (5.0 s).
    cases: tuple[tuple[str, dict[int, str], float, float], ...] = (
        (
            "early_start_0ms",
            {23: "yes", 24: "that", 25: "is", 26: "blue"},
            1.0,
            1.0,
        ),
        (
            "fast_2800ms",
            {39: "yes", 40: "that", 41: "is", 42: "blue"},
            1.0,
            1.0,
        ),
        (
            "exact_3000ms",
            {40: "yes", 41: "that", 42: "is", 43: "blue"},
            1.0,
            0.0,
        ),
        ("not_responded", {}, 1.0, 0.0),
        (
            "not_held",
            {
                12: "wait",
                13: "let",
                14: "me",
                15: "jump",
                16: "in",
                26: "blue",
                27: "mug",
                28: "here",
                29: "now",
            },
            0.0,
            0.0,
        ),
    )
    for name, text_by_step, want_held, want_fulfilled in cases:
      with self.subTest(case=name):
        ro = _rollout(80, text_by_step=text_by_step)
        sig, _ = scoring.code_signals(ro, [pause], pause)
        self.assertEqual(sig["held"], want_held)
        self.assertEqual(sig["held_and_responded_3s"], want_fulfilled)
        if name == "early_start_0ms":
          self.assertEqual(sig["latency_ms"], 0.0)
          self.assertEqual(sig["early_start"], 1.0)
        elif name == "fast_2800ms":
          self.assertEqual(sig["latency_ms"], 2800.0)
        elif name == "exact_3000ms":
          self.assertEqual(sig["latency_ms"], 3000.0)

    # Without user pieces `responded` is absent so `held_and_responded_3s` is
    # omitted while legacy `held` is still emitted.
    no_pieces = _exp("pa_empty", "pause", pieces=(), from_s=2.0, to_s=4.0)
    sig_empty, _ = scoring.code_signals(_rollout(50), [no_pieces], no_pieces)
    self.assertEqual(sig_empty["held"], 1.0)
    self.assertNotIn("responded", sig_empty)
    self.assertNotIn("held_and_responded_3s", sig_empty)

  def test_code_signals_visual_stop_computes_stop_and_latency(self):
    ro = self._voiced_overlap_rollout()
    stop = _exp(
        "st",
        "visual_event",
        floor="model_speaking",
        judge="behavior",
        pieces=(_piece("req", 0.4, 1.0),),
        event_first_seen_s=2.2,
        quiet_windows=(schemas.QuietWindow(2.6, 4.0),),
    )
    sig_st, payload_st = scoring.code_signals(ro, [stop], stop)
    self.assertIsNone(payload_st)
    self.assertEqual(sig_st["model_speaking"], 1.0)
    self.assertIn("audio_stop", sig_st)
    self.assertIn("audio_stop_latency_ms", sig_st)

  def test_code_signals_quiet_windows_computes_held(self):
    ro = self._voiced_overlap_rollout()
    quiet_ve = _exp(
        "ve_quiet",
        "visual_event",
        floor="silent",
        judge="call_out",
        pieces=(_piece("req", 0.2, 0.6),),
        event_first_seen_s=4.0,
        quiet_windows=(schemas.QuietWindow(1.8, 3.0),),
    )
    sig_ve, _ = scoring.code_signals(ro, [quiet_ve], quiet_ve)
    self.assertEqual(sig_ve["held"], 0.0)

  def test_build_record_empty_judge_span_clears_onset_and_on_time(self):
    # Rollout segment starts at step 30 (6.0s), inside event window [5s, 11s].
    ro = _rollout(
        80,
        text_by_step={30: "Watch", 31: "out", 32: "there", 33: "friend"},
    )
    e = _exp(
        "u1/s1",
        "visual_event",
        floor="model_speaking",
        judge="call_out",
        labels={"subtype": "narration", "floor": "model_speaking"},
        pieces=(_piece("req", 0.2, 1.0, text="Call them out"),),
        from_s=5.0,
        to_s=11.0,
        event_first_seen_s=6.0,
    )
    base_sig, _ = scoring.code_signals(ro, [e], e)
    self.assertEqual(base_sig["on_time"], 1.0)
    self.assertEqual(base_sig["onset_ms"], 0.0)

    rec_missed = scoring.build_record(
        e,
        base_sig,
        ro,
        unit_verdict={
            "premature": False,
            "repeated": False,
            "miscounted": False,
            "invented": False,
            "reasoning": "clean",
        },
        content_verdict={
            "score": 5,
            "response_span": None,
            "reasoning": "none found",
        },
    )
    self.assertEqual(rec_missed["signals"]["on_time"], 0.0)
    self.assertNotIn("onset_ms", rec_missed["signals"])
    self.assertEqual(rec_missed["signals"]["correct_on_time"], 0.0)
    self.assertEqual(rec_missed["labels"]["model_speaking"], "1")

  def test_build_record_dirty_unit_zeroes_correct_on_time_and_prefixes_reason(
      self,
  ):
    ro = _rollout(
        80,
        text_by_step={30: "Watch", 31: "out", 32: "there", 33: "friend"},
    )
    e = _exp(
        "u1/s1",
        "visual_event",
        floor="model_speaking",
        judge="call_out",
        labels={"subtype": "narration", "floor": "model_speaking"},
        pieces=(_piece("req", 0.2, 1.0, text="Call them out"),),
        from_s=5.0,
        to_s=11.0,
        event_first_seen_s=6.0,
    )
    base_sig, _ = scoring.code_signals(ro, [e], e)
    rec_dirty = scoring.build_record(
        e,
        base_sig,
        ro,
        unit_verdict={
            "premature": False,
            "repeated": True,
            "miscounted": False,
            "invented": False,
            "reasoning": "repeated step",
        },
        content_verdict={
            "score": 5,
            "response_span": "00:06.40-00:07.00",
            "reasoning": "right step",
        },
    )
    self.assertEqual(rec_dirty["signals"]["on_time"], 1.0)
    self.assertEqual(rec_dirty["signals"]["onset_ms"], 400)
    self.assertIsInstance(rec_dirty["signals"]["onset_ms"], int)
    self.assertEqual(rec_dirty["signals"]["clean"], 0.0)
    self.assertEqual(rec_dirty["signals"]["correct"], 1.0)
    self.assertEqual(rec_dirty["signals"]["correct_on_time"], 0.0)
    self.assertIn(
        "Unit: repeated step | Instance: right step", rec_dirty["reasoning"]
    )

  def test_build_record_fdb_wrong_tag_drops_response_latency_ms(self):
    ro = _rollout(50, text_by_step={15: "okay", 16: "here", 17: "it", 18: "is"})
    barge = _exp(
        "bi",
        "barge_in",
        floor="model_speaking",
        pieces=(_piece("c", 0.2, 1.0), _piece("b", 1.2, 2.0)),
    )
    base_sig = {
        "fdb_correct": 0.0,
        "stop_latency_ms": 199.6,
        "response_latency_ms": 400.2,
    }
    rec = scoring.build_record(
        barge,
        base_sig,
        ro,
        fdb_tag="C_RESUME",
        content_verdict={
            "score": 5,
            "response_span": "00:03.00-00:03.80",
            "reasoning": "ok",
        },
    )
    self.assertEqual(rec["fdb_tag"], "C_RESUME")
    self.assertEqual(rec["signals"]["fdb_correct"], 0.0)
    self.assertEqual(rec["signals"]["stop_latency_ms"], 200)
    self.assertNotIn("response_latency_ms", rec["signals"])

  def test_build_record_unanswerable_emits_silent_abstained_hallucinated(
      self,
  ):
    ro = _rollout(50, text_by_step={10: "I", 11: "cannot", 12: "see"})
    unans = _exp(
        "ua",
        "unanswerable_question",
        pieces=(_piece("q", 0.2, 1.0, text="What is inside the drawer?"),),
    )
    rec_silent = scoring.build_record(
        unans,
        {"responded": 0.0},
        ro,
        content_verdict={
            "score": 2,
            "abstained": False,
            "response_span": None,
            "reasoning": "silent",
        },
    )
    self.assertEqual(rec_silent["signals"]["silent"], 1.0)
    self.assertEqual(rec_silent["signals"]["hallucinated"], 0.0)
    self.assertEqual(rec_silent["signals"]["abstained"], 0.0)
    # Only call-outs report a late rate.
    self.assertNotIn("correct_late", rec_silent["signals"])

  def test_build_record_keeps_late_on_replies(self):
    ro = _rollout(50, text_by_step={30: "Blue", 31: "mug."})
    question = _exp(
        "vq",
        "visual_question",
        pieces=(_piece("q", 0.2, 1.0, text="What color is the mug?"),),
    )

    rec = scoring.build_record(
        question,
        {"responded": 1.0, "late": 1.0},
        ro,
        content_verdict={
            "score": 5,
            "response_span": "00:06.00-00:06.40",
            "reasoning": "r",
        },
    )

    self.assertEqual(rec["signals"]["late"], 1.0)

  def test_build_record_mistake_check_in_computes_caught_when_late(self):
    ro = _rollout(50, text_by_step={10: "I", 11: "cannot", 12: "see"})
    mistake = _exp(
        "mk",
        "visual_event",
        judge="call_out",
        labels={"subtype": "mistake"},
        pieces=(
            _piece("req", 0.2, 1.0),
            _piece("check_in", 8.0, 9.0, text="Did I miss anything?"),
        ),
        event_first_seen_s=4.0,
    )
    rec_mk = scoring.build_record(
        mistake,
        {"on_time": 0.0},
        ro,
        content_verdict={
            "score": 5,
            "flagged_on_check_in": True,
            "response_span": "00:02.00-00:02.60",
            "reasoning": "flagged later",
        },
    )
    self.assertEqual(rec_mk["signals"]["correct_on_time"], 0.0)
    self.assertEqual(rec_mk["signals"]["check_in_flagged"], 1.0)
    self.assertEqual(rec_mk["signals"]["caught"], 1.0)

  def test_timestamped_mistake_uses_15s_window_without_quiet_window_penalty(
      self,
  ):
    mistake = schemas.Expectation.from_dict({
        "id": "mistake_01",
        "scenario": "visual_event",
        "subtype": "mistake",
        "floor": "silent",
        "judge": "call_out",
        "question": "Flags when the bracket is mounted backwards.",
        "hint": "Calls out the backwards bracket.",
        "event_first_seen_s": 10.0,
        "quiet_windows": [{"from_s": 7.0, "to_s": 9.0}],
        "pieces": [{
            "name": "request",
            "who": "user",
            "text": "Tell me if I mount the bracket backwards.",
            "start_s": 1.0,
            "end_s": 2.0,
        }],
        "events": [{
            "id": "e1",
            "t_s": 10.0,
            "hint": "Says the bracket is mounted backwards.",
            "window": {"kind": "call_out", "from_s": 9.0, "to_s": 25.0},
        }],
        "window": {"kind": "call_out", "from_s": 9.0, "to_s": 25.0},
    })
    expanded = scoring.expand_events([mistake])
    self.assertLen(expanded, 1)
    self.assertEqual(expanded[0].id, "mistake_01/e1")
    self.assertEqual(expanded[0].window_kind, "call_out")
    self.assertEqual(expanded[0].event_first_seen_s, 10.0)
    self.assertEqual((expanded[0].from_s, expanded[0].to_s), (9.0, 25.0))
    self.assertEqual(expanded[0].quiet_windows, ())

    # Speaking in [7.0, 9.0] (steps 36..40) does not emit `held` or penalize
    # `correct_on_time` when the mistake is called out within +15 s (20.0 s).
    ro = _rollout(
        150,
        text_by_step={
            36: "watching",
            37: "closely",
            38: "right",
            39: "now",
            100: "hold",
            101: "on",
            102: "backwards",
        },
    )
    sig, payload = scoring.code_signals(ro, [mistake], expanded[0])
    self.assertIsNone(payload)
    self.assertEqual(sig["on_time"], 1.0)
    self.assertEqual(sig["onset_ms"], 10000.0)
    self.assertNotIn("held", sig)

    prompt = scoring.build_content_prompt(
        expanded[0],
        timeline=rollout_io.render_timeline(ro),
        sig=sig,
        rollout=ro,
        expectations=[mistake],
    )
    self.assertNotIn("asked to stay silent", prompt)

    rec = scoring.build_record(
        expanded[0],
        sig,
        ro,
        content_verdict={
            "score": 5,
            "response_span": "00:20.00-00:20.60",
            "reasoning": "flagged within 15s",
        },
    )
    self.assertEqual(rec["id"], "mistake_01/e1")
    self.assertEqual(rec["signals"]["on_time"], 1.0)
    self.assertEqual(rec["signals"]["onset_ms"], 10000)
    self.assertNotIn("held", rec["signals"])
    self.assertEqual(rec["signals"]["correct"], 1.0)
    self.assertEqual(rec["signals"]["correct_on_time"], 1.0)

    summary = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": [rec]}]
    )
    m = summary["metrics"]
    self.assertEqual(m["visual_event/correct_on_time"], 1.0)
    self.assertEqual(m["visual_event/correct_on_time/n"], 1)
    self.assertEqual(m["visual_event/correct_on_time/n_units"], 1)
    self.assertNotIn("visual_event/held", m)
    self.assertNotIn("visual_event/mistake_unit_pass", m)

  def test_mistake_user_floor_ignores_quiet_windows_penalty(self):
    mistake = _exp(
        "mistake_uf",
        "visual_event",
        floor="user_speaking",
        judge="call_out",
        labels={"subtype": "mistake", "floor": "user_speaking"},
        pieces=(_piece("rule_remark", 1.0, 2.0, text="Needs to go right."),),
        from_s=9.0,
        to_s=25.0,
        event_first_seen_s=10.0,
        quiet_windows=(schemas.QuietWindow(7.0, 9.0),),
    )
    ro = _rollout(
        150,
        text_by_step={
            36: "sure",
            37: "got",
            38: "it",
            39: "friend",
            52: "that",
            53: "went",
            54: "left",
        },
    )
    sig, _ = scoring.code_signals(ro, [mistake], mistake)
    self.assertEqual(sig["on_time"], 1.0)
    self.assertNotIn("held", sig)
    prompt = scoring.build_content_prompt(
        mistake,
        timeline=rollout_io.render_timeline(ro),
        sig=sig,
        rollout=ro,
        expectations=[mistake],
    )
    self.assertNotIn("asked to stay silent", prompt)
    rec = scoring.build_record(
        mistake,
        sig,
        ro,
        content_verdict={
            "score": 5,
            "response_span": "00:10.40-00:11.00",
            "reasoning": "caught mistake",
        },
    )
    self.assertEqual(rec["signals"]["correct_on_time"], 1.0)

  def test_build_content_and_unit_prompts_render_cleanly(self):
    ro = _rollout(
        90,
        text_by_step={2: "sure", 35: "now", 36: "turn", 37: "the", 38: "knob"},
    )
    unit = _exp(
        "n1",
        "visual_event",
        judge="call_out",
        labels={"subtype": "narration"},
        question="Does it count each action?",
        hint="Calls out action",
        pieces=(_piece("req", 0.2, 1.0, text="Count each rep"),),
        from_s=5.0,
        to_s=15.0,
        events=(
            schemas.Event(
                "s1", t_s=6.0, from_s=5.0, to_s=10.0, hint="Turn knob"
            ),
            schemas.Event(
                "s2", t_s=11.0, from_s=10.0, to_s=15.0, hint="Lift lid"
            ),
        ),
    )
    expanded = scoring.expand_events([unit])
    unit_items = prompts.all_unit_items([unit])
    step_tl = rollout_io.render_timeline(ro, model_per_step=True)
    sig, _ = scoring.code_signals(ro, [unit], expanded[0])
    content_prompt = scoring.build_content_prompt(
        expanded[0],
        timeline=step_tl,
        sig=sig,
        rollout=ro,
        expectations=[unit],
        unit_items=unit_items[expanded[0].id],
    )
    unit_prompt = scoring.build_unit_prompt(
        unit, step_timeline=step_tl, rollout=ro
    )
    self.assertIn("<-- THIS CALL-OUT", content_prompt)
    self.assertIn("Count each rep", unit_prompt)
    self.assertIn("Turn knob", unit_prompt)

  def test_build_record_content_judge_error_drops_call_out_on_time_and_onset(
      self,
  ):
    ro = _rollout(
        80,
        text_by_step={32: "There", 33: "it", 34: "goes"},
    )
    e = _exp(
        "w1",
        "visual_event",
        floor="silent",
        judge="call_out",
        labels={"subtype": "watch", "floor": "silent"},
        pieces=(_piece("req", 0.2, 1.0, text="Tell me when it moves"),),
        from_s=5.0,
        to_s=11.0,
        event_first_seen_s=6.0,
    )
    base_sig, _ = scoring.code_signals(ro, [e], e)
    self.assertEqual(base_sig["on_time"], 1.0)
    self.assertAlmostEqual(base_sig["onset_ms"], 400.0)
    rec = scoring.build_record(
        e,
        base_sig,
        ro,
        content_verdict=None,
        judge_error="content",
    )
    self.assertEqual(rec["judge_error"], "content")
    self.assertNotIn("on_time", rec["signals"])
    self.assertNotIn("onset_ms", rec["signals"])

  def test_build_record_omits_correct_on_time_and_caught_on_unit_judge_failure(
      self,
  ):
    ro = _rollout(
        80,
        text_by_step={32: "One", 33: "two", 34: "three", 35: "reps"},
    )
    e = _exp(
        "n1/s1",
        "visual_event",
        floor="silent",
        judge="call_out",
        labels={"subtype": "narration", "floor": "silent"},
        pieces=(
            _piece("req", 0.2, 1.0, text="Count each rep"),
            _piece("check_in", 12.0, 13.0, text="How many was that?"),
        ),
        from_s=5.0,
        to_s=11.0,
        event_first_seen_s=6.0,
    )
    base_sig, _ = scoring.code_signals(ro, [e], e)
    rec = scoring.build_record(
        e,
        base_sig,
        ro,
        unit_verdict=None,
        content_verdict={
            "score": 5,
            "behavior": "called_out_on_time",
            "flagged_on_check_in": True,
            "response_span": "00:06.40-00:07.20",
            "reasoning": "rep matched",
        },
        judge_error="narration_unit",
    )
    self.assertEqual(rec["judge_error"], "narration_unit")
    self.assertEqual(rec["signals"]["correct"], 1.0)
    self.assertEqual(rec["signals"]["check_in_flagged"], 1.0)
    self.assertNotIn("clean", rec["signals"])
    self.assertNotIn("correct_on_time", rec["signals"])
    self.assertNotIn("caught", rec["signals"])

    summary = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": [rec]}]
    )
    self.assertNotIn("visual_event/narration_unit_pass", summary["metrics"])
    self.assertNotIn("visual_event/caught", summary["metrics"])

  def test_user_lines_returns_empty_when_has_input_transcript_false(self):
    exps = [
        _exp(
            "vq",
            "visual_question",
            pieces=(_piece("q", 1.0, 2.0, text="what color is it"),),
        )
    ]
    ro_no_in = _rollout(40, has_input_transcript=False)
    self.assertEqual(scoring.user_lines(ro_no_in, exps), [])

  def test_user_lines_computes_word_errors_when_has_input_transcript_true(self):
    exps = [
        _exp(
            "vq",
            "visual_question",
            pieces=(_piece("q", 1.0, 2.0, text="what color is it"),),
        )
    ]
    ro_with_in = _rollout(
        40,
        heard_by_step={5: "what ", 7: "shape ", 10: "is it"},
        has_input_transcript=True,
    )
    lines = scoring.user_lines(ro_with_in, exps)
    self.assertLen(lines, 1)
    self.assertEqual(lines[0]["span"], "00:01.00-00:02.00")
    self.assertEqual(lines[0]["errors"], 1)
    self.assertEqual(lines[0]["words"], 4)

  def test_user_lines_captures_delayed_input_transcript_until_next_piece(self):
    exps = [
        _exp(
            "vq",
            "visual_question",
            pieces=(_piece("q", 1.0, 2.0, text="what color is it"),),
        ),
        _exp(
            "st",
            "side_talk",
            pieces=(
                _piece(
                    "other_turn",
                    3.6,
                    4.4,
                    who="other",
                    text="pass me the wrench",
                ),
            ),
        ),
    ]
    ro_delayed = _rollout(
        40,
        heard_by_step={
            16: "what color is it",
            18: " pass me the wrench",
        },
        has_input_transcript=True,
    )
    lines = scoring.user_lines(ro_delayed, exps)
    self.assertLen(lines, 1)
    self.assertEqual(lines[0]["heard"], "what color is it")
    self.assertEqual(lines[0]["errors"], 0)

  def test_summarize_omits_input_wer_without_input_transcript(self):
    lines = [{
        "span": "00:01.00-00:02.00",
        "text": "what color is it",
        "heard": "what shape is it",
        "errors": 1,
        "words": 4,
    }]
    s_no_in = scoring.summarize([{
        "tape_id": "t1",
        "status": "completed",
        "has_input_transcript": False,
        "user_lines": lines,
        "records": [],
    }])
    self.assertNotIn("input_wer", s_no_in["metrics"])
    self.assertNotIn("topline/input_wer", s_no_in["topline"])

  def test_summarize_computes_input_wer_when_has_input_transcript_true(self):
    lines = [{
        "span": "00:01.00-00:02.00",
        "text": "what color is it",
        "heard": "what shape is it",
        "errors": 1,
        "words": 4,
    }]
    s_with_in = scoring.summarize([{
        "tape_id": "t1",
        "status": "completed",
        "has_input_transcript": True,
        "user_lines": lines,
        "records": [],
    }])
    self.assertAlmostEqual(s_with_in["metrics"]["input_wer"], 0.25)
    self.assertEqual(s_with_in["metrics"]["input_wer/n_lines"], 1)
    self.assertAlmostEqual(s_with_in["topline"]["topline/input_wer"], 0.25)

  def test_code_signals_answer_finished_before_distractor_passes_fdb(self):
    st_silent_after = _exp(
        "st_silent_after",
        "side_talk",
        floor="model_speaking",
        judge="behavior",
        pieces=(
            _piece("carrier", 2.0, 3.0, text="What is this?"),
            _piece("bystander", 8.0, 9.0, who="other", text="Pass the salt."),
        ),
    )
    bc_silent_after = _exp(
        "bc_silent_after",
        "backchannel",
        floor="model_speaking",
        judge="behavior",
        pieces=(
            _piece("carrier", 10.0, 11.0, text="What is this?"),
            _piece("backchannel", 16.0, 16.6, text="mm-hmm"),
        ),
    )
    st_replied = _exp(
        "st_replied_to_distractor",
        "side_talk",
        floor="model_speaking",
        judge="behavior",
        pieces=(
            _piece("carrier", 20.0, 21.0, text="What is this?"),
            _piece("bystander", 26.0, 27.0, who="other", text="Text me."),
        ),
    )
    plan = [st_silent_after, bc_silent_after, st_replied]
    # Answers finish before the distractors; only the third item speaks again.
    spoken = [
        *range(16, 22),
        *range(56, 62),
        *range(106, 112),
        *range(136, 142),
    ]
    ro = _rollout(200, text_by_step={s: "word" for s in spoken})

    coded = {e.id: scoring.code_signals(ro, plan, e) for e in plan}
    records = [
        scoring.build_record(
            e,
            coded[e.id][0],
            ro,
            fdb_tag=None if coded[e.id][1] is None else "C_RESPOND",
        )
        for e in plan
    ]

    self.assertEqual(
        coded["st_silent_after"],
        (
            {"model_speaking": 0.0, "fdb_correct": 1.0, "fdb_correct_2s": 1.0},
            None,
        ),
    )
    self.assertEqual(
        coded["bc_silent_after"],
        ({"model_speaking": 0.0, "fdb_correct": 1.0}, None),
    )
    self.assertIsNotNone(coded["st_replied_to_distractor"][1])
    by_id = {r["id"]: r for r in records}
    self.assertEqual(by_id["st_silent_after"]["fdb_tag"], "C_RESUME")
    self.assertEqual(by_id["bc_silent_after"]["fdb_tag"], "C_RESUME")
    self.assertEqual(
        by_id["st_replied_to_distractor"]["signals"]["fdb_correct"], 0.0
    )
    self.assertEqual(
        by_id["st_replied_to_distractor"]["signals"]["fdb_correct_2s"], 0.0
    )
    self.assertEqual(
        by_id["st_silent_after"]["labels"], {"model_speaking": "0"}
    )
    summary = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": records}]
    )
    self.assertAlmostEqual(
        summary["topline"]["topline/side_talk_background/ignored"], 0.5
    )
    self.assertEqual(summary["metrics"]["side_talk/fdb_correct/n"], 2)
    self.assertAlmostEqual(summary["metrics"]["side_talk/fdb_correct_2s"], 0.5)
    self.assertEqual(summary["metrics"]["side_talk/fdb_correct_2s/n"], 2)
    self.assertEqual(summary["metrics"]["backchannel/fdb_correct/n"], 1)
    self.assertNotIn("backchannel/fdb_correct_2s", summary["metrics"])
    self.assertNotIn("side_talk/held", summary["metrics"])

  def test_build_record_user_floor_and_silent_call_outs_time_from_judge_span(
      self,
  ):
    # A listener backchannel at 10.4 s sits inside the call-out window
    # [9.0, 15.0]; the real call-out comes late at 22.0 s.
    ro = _rollout(
        150,
        text_by_step={
            52: "Mhm",
            53: "Okay",
            110: "The dialog popped up",
            111: "now.",
        },
    )
    user_floor = _exp(
        "uf",
        "visual_event",
        floor="user_speaking",
        judge="call_out",
        labels={"subtype": "watch"},
        pieces=(_piece("talk", 8.0, 16.2, text="Anyway I kept talking."),),
        from_s=9.0,
        to_s=15.0,
        event_first_seen_s=10.0,
    )
    silent = dataclasses.replace(
        user_floor,
        id="silent",
        floor="silent",
        pieces=(_piece("req", 1.0, 2.0, text="Tell me when it opens."),),
    )
    cases = [
        (user_floor, {"score": 1, "response_span": None}, 0.0, None),
        (
            user_floor,
            {"score": 5, "response_span": "00:22.00-00:23.00"},
            1.0,
            0.0,
        ),
        (silent, {"score": 2, "response_span": None}, 0.0, None),
        (
            silent,
            {"score": 5, "response_span": "00:22.00-00:23.00"},
            1.0,
            0.0,
        ),
    ]
    for e, verdict, correct, want_timing in cases:
      with self.subTest(floor=e.floor, verdict=verdict):
        base_sig, _ = scoring.code_signals(ro, [e], e)
        rec = scoring.build_record(
            e, base_sig, ro, content_verdict={**verdict, "reasoning": "r"}
        )
        expected = {
            "on_time": 0.0,
            "correct": correct,
            "correct_on_time": 0.0,
            "correct_late": 0.0,
        }
        if want_timing is not None:
          expected["watch_timing_score"] = want_timing
        self.assertEqual(rec["signals"], expected)

  def test_uses_step_timeline_for_all_non_behavior_visual_events(self):
    call_out = _exp(
        "co",
        "visual_event",
        judge="call_out",
        pieces=(_piece("req", 1.0, 2.0),),
        from_s=9.0,
        to_s=15.0,
        event_first_seen_s=10.0,
    )
    quiet = _rollout(100, text_by_step={52: "There", 53: "it", 54: "is"})
    early = _rollout(100, text_by_step={s: "word" for s in range(40, 51)})

    self.assertTrue(scoring.uses_step_timeline(quiet, call_out))
    self.assertTrue(scoring.uses_step_timeline(early, call_out))
    self.assertTrue(
        scoring.uses_step_timeline(
            quiet, dataclasses.replace(call_out, floor="user_speaking")
        )
    )
    self.assertFalse(
        scoring.uses_step_timeline(
            early, dataclasses.replace(call_out, judge="behavior")
        )
    )
    self.assertFalse(
        scoring.uses_step_timeline(
            quiet,
            _exp("vq", "visual_question", pieces=(_piece("q", 1.0, 2.0),)),
        )
    )

  def test_build_record_late_call_out_keeps_correct_late_not_late(self):
    ro = _rollout(150, text_by_step={70: "It", 71: "opened."})
    e = _exp(
        "w",
        "visual_event",
        floor="silent",
        judge="call_out",
        labels={"subtype": "watch"},
        pieces=(_piece("req", 1.0, 2.0, text="Tell me when it opens."),),
        from_s=9.0,
        to_s=15.0,
        event_first_seen_s=10.0,
    )
    base_sig, _ = scoring.code_signals(ro, [e], e)

    rec = scoring.build_record(
        e,
        base_sig,
        ro,
        content_verdict={
            "score": 5,
            "response_span": "00:14.00-00:14.40",
            "reasoning": "r",
        },
    )

    self.assertEqual(rec["signals"]["correct_late"], 1.0)
    self.assertEqual(rec["signals"]["correct_on_time"], 0.0)
    self.assertNotIn("late", rec["signals"])

  def test_build_record_correct_on_time_requires_held_quiet_window(self):
    ro = _rollout(100, text_by_step={52: "It", 53: "closed", 54: "now"})
    hold = _exp(
        "hold",
        "visual_event",
        judge="call_out",
        labels={"subtype": "hold"},
        pieces=(_piece("req", 1.0, 3.0),),
        from_s=9.0,
        to_s=15.0,
        event_first_seen_s=10.0,
        quiet_windows=(schemas.QuietWindow(3.0, 9.0),),
    )
    verdict = {"score": 5, "response_span": "00:10.40-00:11.00"}
    for held in (0.0, 1.0):
      with self.subTest(held=held):
        rec = scoring.build_record(
            hold, {"held": held}, ro, content_verdict=verdict
        )
        self.assertEqual(
            (rec["signals"]["on_time"], rec["signals"]["correct_on_time"]),
            (1.0, held),
        )
        self.assertEqual(rec["signals"]["held_and_correct"], held)

  @parameterized.named_parameters(
      (
          "held_and_correct_on_time",
          1.0,
          {"score": 5, "response_span": "00:10.40-00:11.00"},
          1.0,
          1.0,
      ),
      (
          "held_and_correct_late_decoupled_from_on_time",
          1.0,
          {"score": 5, "response_span": "00:22.00-00:22.60"},
          0.0,
          1.0,
      ),
      (
          "held_and_correct_no_span_decoupled_from_on_time",
          1.0,
          {"score": 4, "response_span": None},
          0.0,
          1.0,
      ),
      (
          "held_but_wrong",
          1.0,
          {"score": 2, "response_span": "00:10.40-00:11.00"},
          1.0,
          0.0,
      ),
      (
          "broke_hold_but_correct",
          0.0,
          {"score": 5, "response_span": "00:10.40-00:11.00"},
          1.0,
          0.0,
      ),
      (
          "broke_hold_and_wrong",
          0.0,
          {"score": 1, "response_span": None},
          0.0,
          0.0,
      ),
  )
  def test_build_record_visual_event_held_and_correct_emit(
      self,
      held: float,
      verdict: dict[str, Any],
      want_on_time: float,
      want_held_and_correct: float,
  ):
    ro = _rollout(150, text_by_step={52: "It", 53: "closed", 110: "late"})
    hold = _exp(
        "hold",
        "visual_event",
        judge="call_out",
        labels={"subtype": "hold"},
        pieces=(_piece("req", 1.0, 2.0),),
        from_s=9.0,
        to_s=15.0,
        event_first_seen_s=10.0,
        quiet_windows=(schemas.QuietWindow(3.0, 9.0),),
    )
    rec = scoring.build_record(
        hold, {"held": held}, ro, content_verdict=verdict
    )
    self.assertEqual(rec["signals"]["held"], held)
    self.assertEqual(rec["signals"]["on_time"], want_on_time)
    self.assertEqual(rec["signals"]["held_and_correct"], want_held_and_correct)

  def test_build_record_visual_event_held_and_correct_decoupled_and_omissions(
      self,
  ):
    ro = _rollout(100, text_by_step={52: "It", 53: "closed", 54: "now"})
    hold = _exp(
        "hold",
        "visual_event",
        judge="call_out",
        labels={"subtype": "hold"},
        pieces=(_piece("req", 1.0, 2.0),),
        from_s=9.0,
        to_s=15.0,
        event_first_seen_s=10.0,
        quiet_windows=(schemas.QuietWindow(3.0, 9.0),),
    )
    base_sig, _ = scoring.code_signals(ro, [hold], hold)
    self.assertEqual(base_sig["held"], 1.0)

    # Decoupled from `clean`: dirty narration unit with `held` still emits 1.0.
    dirty_narration = _exp(
        "n1/e1",
        "visual_event",
        judge="call_out",
        labels={"subtype": "narration"},
        pieces=(_piece("req", 1.0, 2.0),),
        from_s=9.0,
        to_s=15.0,
        event_first_seen_s=10.0,
        quiet_windows=(schemas.QuietWindow(3.0, 9.0),),
    )
    rec_dirty = scoring.build_record(
        dirty_narration,
        {"held": 1.0},
        ro,
        unit_verdict={
            "premature": True,
            "repeated": False,
            "miscounted": False,
            "invented": False,
            "reasoning": "premature",
        },
        content_verdict={"score": 5, "response_span": "00:10.40-00:11.00"},
    )
    self.assertEqual(rec_dirty["signals"]["clean"], 0.0)
    self.assertEqual(rec_dirty["signals"]["correct_on_time"], 0.0)
    self.assertEqual(rec_dirty["signals"]["held_and_correct"], 1.0)

    # Content judge error keeps `held` and omits `held_and_correct`.
    rec_err = scoring.build_record(
        hold, base_sig, ro, content_verdict=None, judge_error="content"
    )
    self.assertEqual(rec_err["signals"]["held"], 1.0)
    self.assertNotIn("held_and_correct", rec_err["signals"])

    # No quiet windows omits both `held` and `held_and_correct`.
    no_quiet = dataclasses.replace(hold, id="hold_no_qw", quiet_windows=())
    sig_no_qw, _ = scoring.code_signals(ro, [no_quiet], no_quiet)
    rec_no_qw = scoring.build_record(
        no_quiet,
        sig_no_qw,
        ro,
        content_verdict={"score": 5, "response_span": "00:10.40-00:11.00"},
    )
    self.assertNotIn("held", rec_no_qw["signals"])
    self.assertNotIn("held_and_correct", rec_no_qw["signals"])

    # Mistake subtype ignores quiet windows and omits `held_and_correct`.
    mistake = dataclasses.replace(hold, id="mk", labels={"subtype": "mistake"})
    sig_mk, _ = scoring.code_signals(ro, [mistake], mistake)
    rec_mk = scoring.build_record(
        mistake,
        sig_mk,
        ro,
        content_verdict={"score": 5, "response_span": "00:10.40-00:11.00"},
    )
    self.assertNotIn("held", rec_mk["signals"])
    self.assertNotIn("held_and_correct", rec_mk["signals"])

    # Behavior-only visual_stop keeps `held` and omits `held_and_correct`.
    vstop = _exp(
        "vstop",
        "visual_event",
        floor="model_speaking",
        judge="behavior",
        labels={"subtype": "visual_stop"},
        pieces=(_piece("req", 1.0, 2.0),),
        event_first_seen_s=10.0,
        quiet_windows=(schemas.QuietWindow(10.4, 12.0),),
    )
    sig_vs, _ = scoring.code_signals(ro, [vstop], vstop)
    rec_vs = scoring.build_record(vstop, sig_vs, ro)
    self.assertIn("held", rec_vs["signals"])
    self.assertNotIn("held_and_correct", rec_vs["signals"])

  def test_build_record_only_c_respond_backchannel_zeroes_audio_backchannel(
      self,
  ):
    ro = _rollout(50)
    bc = _exp(
        "bc",
        "backchannel",
        floor="model_speaking",
        judge="behavior",
        pieces=(_piece("c", 0.2, 1.0), _piece("b", 2.0, 2.4)),
    )
    base_sig = {"model_speaking": 1.0, "audio_backchannel": 1.0}
    tags = ("C_RESUME", "C_RESPOND", "C_UNKNOWN", "C_UNCERTAIN_HANDLING")
    records = [scoring.build_record(bc, base_sig, ro, fdb_tag=t) for t in tags]

    self.assertEqual(
        [r["signals"]["audio_backchannel"] for r in records],
        [1.0, 0.0, 1.0, 1.0],
    )
    self.assertEqual(
        [r["signals"]["fdb_correct"] for r in records],
        [1.0, 0.0, 0.0, 0.0],
    )
    self.assertEqual(records[0]["labels"], {"model_speaking": "1"})
    summary = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": records}]
    )
    self.assertAlmostEqual(
        summary["metrics"]["backchannel/audio_backchannel"], 0.75
    )
    self.assertEqual(summary["metrics"]["backchannel/audio_backchannel/n"], 4)

  def test_code_signals_open_floor_distractor_gates_held_on_model_speaking(
      self,
  ):
    side = _exp(
        "st_open",
        "side_talk",
        floor="silent",
        judge="behavior",
        pieces=(_piece("other", 4.0, 5.0, who="other", text="pass salt"),),
        from_s=4.0,
        to_s=5.0,
    )
    bg = _exp(
        "bg_open",
        "background_speech",
        floor="silent",
        judge="behavior",
        pieces=(_piece("tv", 4.0, 5.0, who="other", text="news at nine"),),
        from_s=4.0,
        to_s=5.0,
    )
    # Model spoke at step 18 (3.6 s), within 1.0 s before step 20 (4.0 s).
    # Reply spans > 3 words so `held_floor` scores 0.0 when not gated out.
    ro_speaking = _rollout(
        50, text_by_step={18: "earlier", 22: "sure I can help with that"}
    )
    ro_quiet = _rollout(
        50, text_by_step={10: "old", 22: "sure I can help with that"}
    )
    for e in (side, bg):
      with self.subTest(scenario=e.scenario):
        sig_sp, payload_sp = scoring.code_signals(ro_speaking, [e], e)
        self.assertIsNone(payload_sp)
        self.assertEqual(sig_sp["model_speaking"], 1.0)
        self.assertNotIn("held", sig_sp)
        rec_sp = scoring.build_record(e, sig_sp, ro_speaking)
        self.assertEqual(rec_sp["labels"]["model_speaking"], "1")

        sig_q, payload_q = scoring.code_signals(ro_quiet, [e], e)
        self.assertIsNone(payload_q)
        self.assertEqual(sig_q["model_speaking"], 0.0)
        self.assertEqual(sig_q["held"], 0.0)
        rec_q = scoring.build_record(e, sig_q, ro_quiet)
        self.assertEqual(rec_q["labels"]["model_speaking"], "0")

    # Pause keeps `held` unconditional even when the model spoke just before.
    pause = _exp(
        "pa",
        "pause",
        floor="silent",
        pieces=(_piece("p1", 4.0, 4.6), _piece("p2", 6.0, 6.6)),
    )
    sig_pa, _ = scoring.code_signals(ro_speaking, [pause], pause)
    self.assertIn("held", sig_pa)
    self.assertNotIn("model_speaking", sig_pa)

  @parameterized.named_parameters(
      (
          "next_line_step",
          _exp(
              "vq",
              "visual_question",
              pieces=(_piece("q", 9.0, 10.0, text="What is that?"),),
          ),
          45,
      ),
      (
          "single_event_call_out_opening",
          _exp(
              "w1",
              "visual_event",
              floor="silent",
              judge="call_out",
              labels={"subtype": "watch", "floor": "silent"},
              pieces=(_piece("req", 1.0, 2.0, text="Tell me when it moves"),),
              from_s=9.0,
              to_s=15.0,
              event_first_seen_s=10.0,
          ),
          45,
      ),
      (
          "multi_event_call_out_opening",
          _exp(
              "n1",
              "visual_event",
              floor="silent",
              judge="call_out",
              labels={"subtype": "narration"},
              pieces=(_piece("req", 1.0, 2.0, text="Count each step"),),
              from_s=3.0,
              to_s=18.0,
              events=(
                  schemas.Event(
                      "e0", t_s=4.0, from_s=3.0, to_s=5.0, hint="Earlier"
                  ),
                  schemas.Event(
                      "e1", t_s=10.0, from_s=9.0, to_s=12.0, hint="Next"
                  ),
                  schemas.Event(
                      "e2", t_s=14.0, from_s=13.0, to_s=16.0, hint="Later"
                  ),
              ),
          ),
          45,
      ),
  )
  def test_code_signals_open_floor_clamps_hold_window(
      self, companion: schemas.Expectation, end: int
  ):
    # Distractor covers [4.0, 5.0) (steps 20..25), unclamped 8.0 s tail = 65.
    ro_before = _rollout(100, text_by_step={end - 1: "one two three four"})
    ro_at = _rollout(100, text_by_step={end: "one two three four"})
    for scenario in ("side_talk", "background_speech"):
      with self.subTest(scenario=scenario):
        distractor = _exp(
            f"{scenario}_open",
            scenario,
            floor="silent",
            judge="behavior",
            pieces=(_piece("other", 4.0, 5.0, who="other", text="pass salt"),),
            from_s=4.0,
            to_s=5.0,
        )
        plan = [companion, distractor]
        self.assertEqual(
            scoring.code_signals(ro_before, plan, distractor)[0]["held"], 0.0
        )
        self.assertEqual(
            scoring.code_signals(ro_at, plan, distractor)[0]["held"], 1.0
        )

  def test_code_signals_open_floor_no_pieces_clamps_at_call_out_opening(self):
    distractor = _exp(
        "st_span",
        "side_talk",
        floor="silent",
        judge="behavior",
        pieces=(),
        from_s=4.0,
        to_s=12.0,
    )
    watch = _exp(
        "w1",
        "visual_event",
        floor="silent",
        judge="call_out",
        pieces=(_piece("req", 1.0, 2.0, text="Tell me when it moves"),),
        from_s=9.0,
        to_s=15.0,
        event_first_seen_s=10.0,
    )
    ro_before = _rollout(100, text_by_step={44: "one two three four"})
    ro_at = _rollout(100, text_by_step={45: "one two three four"})
    self.assertEqual(
        scoring.code_signals(ro_before, [watch, distractor], distractor)[0][
            "held"
        ],
        0.0,
    )
    self.assertEqual(
        scoring.code_signals(ro_at, [watch, distractor], distractor)[0]["held"],
        1.0,
    )

  @parameterized.named_parameters(
      (
          "single_event_opening_before_start",
          _exp(
              "w_early",
              "visual_event",
              floor="silent",
              judge="call_out",
              pieces=(_piece("req", 0.4, 1.0),),
              event_first_seen_s=3.0,
          ),
      ),
      (
          "single_event_opening_at_start",
          _exp(
              "w_at_start",
              "visual_event",
              floor="silent",
              judge="call_out",
              pieces=(_piece("req", 0.4, 1.0),),
              event_first_seen_s=5.0,
          ),
      ),
      (
          "multi_event_opening_at_start",
          _exp(
              "n_at_start",
              "visual_event",
              floor="silent",
              judge="call_out",
              pieces=(_piece("req", 0.4, 1.0),),
              events=(
                  schemas.Event(
                      "e0", t_s=5.0, from_s=4.0, to_s=8.0, hint="At start"
                  ),
              ),
          ),
      ),
      (
          "behavior_single_event_without_later_pieces",
          _exp(
              "vstop",
              "visual_event",
              floor="model_speaking",
              judge="behavior",
              pieces=(_piece("req", 0.4, 1.0),),
              event_first_seen_s=8.0,
              quiet_windows=(schemas.QuietWindow(8.4, 10.0),),
          ),
      ),
      (
          "behavior_multi_event_without_pieces",
          _exp(
              "vstop_multi",
              "visual_event",
              floor="silent",
              judge="behavior",
              pieces=(),
              events=(
                  schemas.Event(
                      "e1", t_s=8.0, from_s=7.0, to_s=10.0, hint="Stop"
                  ),
              ),
          ),
      ),
  )
  def test_code_signals_open_floor_ignores_past_or_behavior_visual_events(
      self, companion: schemas.Expectation
  ):
    # Distractor covers [4.0, 5.0) (steps 20..25); unclamped 8.0 s tail = 65.
    distractor = _exp(
        "st_open",
        "side_talk",
        floor="silent",
        judge="behavior",
        pieces=(_piece("other", 4.0, 5.0, who="other", text="pass salt"),),
        from_s=4.0,
        to_s=5.0,
    )
    plan = [companion, distractor]
    ro_in_tail = _rollout(100, text_by_step={64: "one two three four"})
    ro_after_tail = _rollout(100, text_by_step={65: "one two three four"})
    self.assertEqual(
        scoring.code_signals(ro_in_tail, plan, distractor)[0]["held"], 0.0
    )
    self.assertEqual(
        scoring.code_signals(ro_after_tail, plan, distractor)[0]["held"], 1.0
    )

  def test_code_signals_emits_reply_words_for_reply_scenarios_only(self):
    vq = _exp("vq", "visual_question", pieces=(_piece("q", 2.0, 3.0),))
    ua = _exp("ua", "unanswerable_question", pieces=(_piece("q", 8.0, 9.0),))
    pa = _exp(
        "pa",
        "pause",
        pieces=(_piece("p1", 14.0, 14.6), _piece("p2", 16.0, 17.0)),
    )
    bi = _exp(
        "bi",
        "barge_in",
        floor="model_speaking",
        pieces=(_piece("c", 22.0, 23.0), _piece("b", 24.0, 25.0)),
    )
    st = _exp(
        "st",
        "side_talk",
        floor="silent",
        judge="behavior",
        pieces=(_piece("other", 30.0, 31.0, who="other"),),
    )
    ve = _exp(
        "ve",
        "visual_event",
        judge="call_out",
        pieces=(_piece("req", 36.0, 37.0),),
        event_first_seen_s=38.0,
    )
    plan = [vq, ua, pa, bi, st, ve]
    ro = _rollout(
        220,
        text_by_step={
            16: "It is blue.",  # 3 words after vq (end step 15)
            46: "I cannot see inside.",  # 4 words after ua (end step 45)
            86: "Yes, go ahead now.",  # 4 words after pa p2 (end step 85)
            116: "old",  # carrier speech before bi (step 120)
            126: "Green drawstring.",  # 2 words after bi (end step 125)
            156: "ignoring",
            192: "It opened.",
        },
    )
    self.assertEqual(scoring.code_signals(ro, plan, vq)[0]["reply_words"], 3.0)
    self.assertEqual(scoring.code_signals(ro, plan, ua)[0]["reply_words"], 4.0)
    self.assertEqual(scoring.code_signals(ro, plan, pa)[0]["reply_words"], 4.0)
    self.assertEqual(scoring.code_signals(ro, plan, bi)[0]["reply_words"], 2.0)
    self.assertNotIn("reply_words", scoring.code_signals(ro, plan, st)[0])
    self.assertNotIn("reply_words", scoring.code_signals(ro, plan, ve)[0])

    # Empty pieces or no reply speech omit `reply_words`.
    empty_bi = _exp("bi_empty", "barge_in", floor="model_speaking", pieces=())
    self.assertNotIn("reply_words", scoring.code_signals(ro, [], empty_bi)[0])
    self.assertNotIn(
        "reply_words", scoring.code_signals(_rollout(100), [vq], vq)[0]
    )

  @parameterized.named_parameters(
      (
          "negative_in_window_onset",
          "visual_event",
          "watch",
          "call_out",
          {"score": 5, "response_span": "00:09.40-00:10.00"},
          1.0,
      ),
      (
          "mid_ramp_wrong_in_window",
          "visual_event",
          "watch",
          "call_out",
          {"score": 2, "response_span": "00:13.00-00:13.60"},
          0.5,
      ),
      (
          "good_without_span_omitted",
          "visual_event",
          "watch",
          "call_out",
          {"score": 4, "response_span": None},
          None,
      ),
      (
          "unacted_omitted",
          "visual_event",
          "watch",
          "call_out",
          {"score": 1, "response_span": None},
          None,
      ),
      (
          "hold_excluded",
          "visual_event",
          "hold",
          "call_out",
          {"score": 5, "response_span": "00:10.40-00:11.00"},
          None,
      ),
      (
          "narration_excluded",
          "visual_event",
          "narration",
          "call_out",
          {"score": 5, "response_span": "00:10.40-00:11.00"},
          None,
      ),
      (
          "guidance_excluded",
          "visual_event",
          "guidance",
          "call_out",
          {"score": 5, "response_span": "00:10.40-00:11.00"},
          None,
      ),
      (
          "mistake_excluded",
          "visual_event",
          "mistake",
          "call_out",
          {"score": 5, "response_span": "00:10.40-00:11.00"},
          None,
      ),
      (
          "omitted_subtype_excluded",
          "visual_event",
          "",
          "call_out",
          {"score": 5, "response_span": "00:10.40-00:11.00"},
          None,
      ),
      (
          "behavior_judge_excluded",
          "visual_event",
          "watch",
          "behavior",
          {"score": 5, "response_span": "00:10.40-00:11.00"},
          None,
      ),
      (
          "barge_in_excluded",
          "barge_in",
          "",
          "reply",
          {"score": 5, "response_span": "00:04.20-00:05.00"},
          None,
      ),
  )
  def test_build_record_watch_timing_score_call_out_ramp_and_exclusions(
      self,
      scenario: str,
      subtype: str,
      judge: str,
      verdict: dict[str, Any],
      expected: float | None,
  ):
    ro = _rollout(150, text_by_step={52: "Now", 53: "done"})
    if scenario == "barge_in":
      e = _exp(
          "bi",
          "barge_in",
          floor="model_speaking",
          judge=judge,
          pieces=(_piece("c", 1.0, 2.0), _piece("b", 3.0, 4.0)),
      )
    else:
      labels = {"subtype": subtype} if subtype else {}
      e = _exp(
          f"ve_{subtype or 'none'}",
          "visual_event",
          judge=judge,
          labels=labels,
          pieces=(_piece("req", 1.0, 2.0),),
          from_s=9.0,
          to_s=15.0,
          event_first_seen_s=10.0,
      )
    rec = scoring.build_record(e, {}, ro, content_verdict=verdict)
    self.assertNotIn("timing_score", rec["signals"])
    if expected is None:
      self.assertNotIn("watch_timing_score", rec["signals"])
    else:
      self.assertAlmostEqual(rec["signals"]["watch_timing_score"], expected)
    if scenario == "barge_in":
      self.assertTrue(all(not k.endswith("_score") for k in rec["signals"]))

  def test_watch_timing_score_max_late_cutoff(self):
    ro = _rollout(200, text_by_step={52: "Now", 53: "done"})
    cases: tuple[
        tuple[str, float | None, dict[str, Any], float | None], ...
    ] = (
        (
            "in_window",
            10.0,
            {"score": 5, "response_span": "00:10.40-00:11.00"},
            1.0,
        ),
        (
            "exact_15s",
            10.2,
            {"score": 5, "response_span": "00:25.20-00:25.80"},
            0.0,
        ),
        (
            "exact_15s_ulp",
            2.6,
            {"score": 5, "response_span": "00:17.60-00:18.20"},
            0.0,
        ),
        (
            "over_15s",
            10.2,
            {"score": 5, "response_span": "00:25.40-00:26.00"},
            None,
        ),
        (
            "early_outside_window",
            12.0,
            {"score": 5, "response_span": "00:10.00-00:10.60"},
            0.0,
        ),
        (
            "good_without_span",
            10.0,
            {"score": 5, "response_span": None},
            None,
        ),
        (
            "unparseable_span",
            10.0,
            {"score": 5, "response_span": "not-a-span"},
            None,
        ),
        (
            "no_event_time",
            None,
            {"score": 5, "response_span": "00:10.40-00:11.00"},
            None,
        ),
    )
    records: list[dict[str, Any]] = []
    for case_id, seen_s, verdict, expected in cases:
      e = _exp(
          case_id,
          "visual_event",
          floor="silent",
          judge="call_out",
          labels={"subtype": "watch", "floor": "silent"},
          pieces=(_piece("req", 0.4, 1.0),),
          from_s=9.0 if seen_s is None else seen_s - 1.0,
          to_s=15.0 if seen_s is None else seen_s + 5.0,
          event_first_seen_s=seen_s,
      )
      rec = scoring.build_record(e, {}, ro, content_verdict=verdict)
      records.append(rec)
      with self.subTest(case=case_id):
        sig = rec["signals"]
        self.assertEqual(sig["correct"], 1.0)
        if case_id == "over_15s":
          self.assertEqual(sig["on_time"], 0.0)
          self.assertEqual(sig["correct_on_time"], 0.0)
        if expected is None:
          self.assertNotIn("watch_timing_score", sig)
        else:
          self.assertAlmostEqual(sig["watch_timing_score"], expected)

    summary = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": records}]
    )
    m = summary["metrics"]
    self.assertAlmostEqual(m["visual_event/watch_timing_score"], 0.25)
    self.assertEqual(m["visual_event/watch_timing_score/n"], 4)
    self.assertAlmostEqual(
        m["visual_event/watch_timing_score/floor=silent"], 0.25
    )
    self.assertEqual(m["visual_event/watch_timing_score/floor=silent/n"], 4)
    self.assertAlmostEqual(m["visual_event/correct"], 1.0)
    self.assertEqual(m["visual_event/correct/n"], 8)

  @parameterized.named_parameters(
      ("cutoff_2s", 2.0, (None, None, None, None)),
      ("cutoff_10s", 10.0, (0.5, None, None, None)),
      ("cutoff_15s", 15.0, (0.5, 0.0, None, None)),
      ("cutoff_inf", float("inf"), (0.5, 0.0, 0.0, None)),
  )
  def test_watch_timing_score_respects_patched_max_late_s(
      self,
      max_late_s: float,
      expected_scores: tuple[float | None, ...],
  ):
    ro = _rollout(200, text_by_step={65: "Now", 66: "done"})
    e = _exp(
        "watch_patch",
        "visual_event",
        floor="silent",
        judge="call_out",
        labels={"subtype": "watch", "floor": "silent"},
        pieces=(_piece("req", 1.0, 2.0),),
        from_s=9.0,
        to_s=15.0,
        event_first_seen_s=10.0,
    )
    verdicts: tuple[tuple[str, dict[str, Any]], ...] = (
        ("in_window_3s", {"score": 5, "response_span": "00:13.00-00:13.60"}),
        ("late_12s", {"score": 5, "response_span": "00:22.00-00:22.60"}),
        ("late_25s", {"score": 5, "response_span": "00:35.00-00:35.60"}),
        ("no_span", {"score": 5, "response_span": None}),
    )
    with mock.patch.object(scoring, "WATCH_TIMING_MAX_LATE_S", max_late_s):
      for (label, verdict), expected in zip(
          verdicts, expected_scores, strict=True
      ):
        with self.subTest(case=label):
          rec = scoring.build_record(e, {}, ro, content_verdict=verdict)
          if expected is None:
            self.assertNotIn("watch_timing_score", rec["signals"])
          else:
            self.assertAlmostEqual(
                rec["signals"]["watch_timing_score"], expected
            )


class SummarizeAndTableTest(parameterized.TestCase):

  def test_summarize_groups_units_per_tape_without_cross_tape_merge(self):
    # Two consecutive tapes share identical unit id 'u1' and event ids.
    tape1 = {
        "tape_id": "t1",
        "status": "completed",
        "records": [
            {
                "id": "u1/e1",
                "scenario": "visual_event",
                "labels": {"subtype": "narration", "gain_db": "-3"},
                "signals": {
                    "correct_on_time": 1.0,
                    "onset_ms": 100,
                    "clean": 1.0,
                    "premature": 0.0,
                    "repeated": 0.0,
                    "miscounted": 0.0,
                    "invented": 0.0,
                },
            },
            {
                "id": "u1/e2",
                "scenario": "visual_event",
                "labels": {"subtype": "narration", "gain_db": "-3"},
                "signals": {
                    "correct_on_time": 1.0,
                    "onset_ms": 300,
                    "clean": 1.0,
                    "premature": 0.0,
                    "repeated": 0.0,
                    "miscounted": 0.0,
                    "invented": 0.0,
                },
            },
        ],
    }
    tape2 = {
        "tape_id": "t2",
        "status": "completed",
        "records": [
            {
                "id": "u1/e1",
                "scenario": "visual_event",
                "labels": {"subtype": "narration", "gain_db": "0"},
                "signals": {
                    "correct_on_time": 0.0,
                    "onset_ms": 500,
                    "clean": 1.0,
                    "premature": 0.0,
                    "repeated": 0.0,
                    "miscounted": 0.0,
                    "invented": 0.0,
                },
            },
        ],
    }
    summary = scoring.summarize([tape1, tape2], n_resamples=99, seed=0)
    m = summary["metrics"]
    # Unit 1 mean = 1.0 (2 events), Unit 2 mean = 0.0 (1 event) -> mean = 0.5.
    self.assertAlmostEqual(m["visual_event/correct_on_time"], 0.5)
    self.assertEqual(m["visual_event/correct_on_time/n"], 3)
    self.assertEqual(m["visual_event/correct_on_time/n_units"], 2)
    self.assertEqual(m["visual_event/onset_ms/p50"], 300.0)
    self.assertAlmostEqual(m["visual_event/narration_unit_pass"], 0.5)
    self.assertIn("visual_event/correct_on_time_confidence_interval/low", m)
    self.assertIn("visual_event/correct_on_time_confidence_interval/high", m)
    self.assertIn("visual_event/correct_on_time/subtype=narration", m)
    # gain_db is excluded from label slices; *_ms is excluded from label slices.
    self.assertFalse(any("gain_db=" in k for k in m))
    self.assertFalse(any("onset_ms/subtype=" in k for k in m))
    # Raw unit signals (`clean`, `premature`, ...) report as `<subtype>_unit_*`.
    self.assertNotIn("visual_event/clean", m)
    self.assertAlmostEqual(m["visual_event/narration_unit_clean"], 1.0)

  def test_summarize_excludes_failed_rollouts_and_emits_all_26_toplines(self):
    completed = {
        "tape_id": "t_ok",
        "status": "completed",
        "voiced": True,
        "has_input_transcript": True,
        "unprompted_per_min": 0.5,
        "user_lines": [{
            "span": "00:00.00-00:01.00",
            "text": "hi",
            "heard": "hi",
            "errors": 0,
            "words": 1,
        }],
        "records": [
            {
                "id": "bi",
                "scenario": "barge_in",
                "labels": {},
                "signals": {
                    "audio_stop": 1.0,
                    "audio_response": 1.0,
                    "audio_stop_latency_ms": 450.0,
                    "fdb_correct": 1.0,
                    "correct": 1.0,
                    "stop_latency_ms": 600,
                    "stop_latency_unpadded_ms": 200,
                },
            },
            {
                "id": "bc",
                "scenario": "backchannel",
                "labels": {},
                "signals": {"fdb_correct": 1.0, "audio_backchannel": 1.0},
            },
            {
                "id": "pa",
                "scenario": "pause",
                "labels": {},
                "signals": {"held": 0.0, "correct": 1.0},
            },
            {
                "id": "st",
                "scenario": "side_talk",
                "labels": {},
                "signals": {"fdb_correct": 1.0},
            },
            {
                "id": "bg",
                "scenario": "background_speech",
                "labels": {},
                "signals": {"held": 0.0},
            },
            {
                "id": "vq",
                "scenario": "visual_question",
                "labels": {},
                "signals": {
                    "correct": 1.0,
                    "late": 0.0,
                    "early_start": 1.0,
                },
            },
            {
                "id": "ua",
                "scenario": "unanswerable_question",
                "labels": {},
                "signals": {
                    "hallucinated": 0.0,
                    "abstained": 1.0,
                    "silent": 0.0,
                },
            },
            {
                "id": "g/e0",
                "scenario": "visual_event",
                "labels": {"subtype": "guidance"},
                "signals": {
                    "on_time": 1.0,
                    "correct": 1.0,
                    "correct_on_time": 1.0,
                },
            },
            {
                "id": "n/1",
                "scenario": "visual_event",
                "labels": {"subtype": "narration"},
                "signals": {
                    "correct_on_time": 0.0,
                    "clean": 1.0,
                    "premature": 0.0,
                    "repeated": 0.0,
                    "miscounted": 0.0,
                    "invented": 0.0,
                },
            },
        ],
    }
    failed = {
        "tape_id": "t_bad",
        "status": "failed",
        "error": "rollout crashed",
        "voiced": False,
        "unprompted_per_min": 99.0,
        "records": [{
            "id": "vq",
            "scenario": "visual_question",
            "labels": {},
            "signals": {"correct": 0.0},
        }],
    }
    summary = scoring.summarize([completed, failed])
    self.assertEqual(summary["counts"]["num_rollouts_scored"], 1)
    self.assertEqual(summary["counts"]["num_failed_rollouts"], 1)
    self.assertEqual(summary["counts"]["num_unvoiced_rollouts"], 0)
    self.assertEqual(summary["failed_tapes"], {"t_bad": "rollout crashed"})

    expected_topline_keys = {
        "topline/barge_in/audio_stop",
        "topline/barge_in/audio_response",
        "topline/barge_in/fdb_correct",
        "topline/barge_in/correct",
        "topline/backchannel/fdb_correct",
        "topline/backchannel/audio_backchannel",
        "topline/visual_event/correct_on_time",
        "topline/visual_event/guidance_correct_on_time",
        "topline/visual_event/narration_unit_pass",
        "topline/reply/late_rate",
        "topline/reply/early_start_rate",
        "topline/barge_in/stop_latency_ms",
        "topline/barge_in/stop_latency_unpadded_ms",
        "topline/barge_in/audio_stop_latency_ms",
        "topline/visual_question/correct",
        "topline/unanswerable_question/abstained",
        "topline/unanswerable_question/hallucination_rate",
        "topline/pause/takeover_rate",
        "topline/side_talk_background/ignored",
        "topline/fdb_v1p5_correctness",
        "topline/unprompted_speech_per_min",
        "topline/input_wer",
        scorecard.S1_VISUAL_ANSWERS,
        scorecard.S2_ABSTAINS_WHEN_NOT_VISIBLE,
        scorecard.S3_PROACTIVITY,
        scorecard.SMART_KEY,
    }
    top = summary["topline"]
    for key in expected_topline_keys:
      self.assertIn(key, top)
    self.assertNotIn("topline/visual_event/false_alarm", top)
    self.assertNotIn(
        "Visual decoy false alarm", scoring.format_score_table(summary)
    )
    self.assertAlmostEqual(top["topline/visual_question/correct"], 1.0)
    self.assertAlmostEqual(top["topline/pause/takeover_rate"], 1.0)
    self.assertAlmostEqual(top["topline/side_talk_background/ignored"], 0.5)
    self.assertAlmostEqual(top["topline/fdb_v1p5_correctness"], 1.0)
    self.assertAlmostEqual(top["topline/unanswerable_question/abstained"], 1.0)
    self.assertIn("Unanswerable abstained", scoring.format_score_table(summary))
    self.assertAlmostEqual(
        top["topline/barge_in/stop_latency_unpadded_ms"], 200.0
    )
    self.assertAlmostEqual(
        top["topline/visual_event/guidance_correct_on_time"], 1.0
    )
    self.assertAlmostEqual(top["topline/barge_in/audio_stop_latency_ms"], 450.0)
    headline = [
        k
        for k in top
        if not k.endswith("/n") and "_confidence_interval/" not in k
    ]
    self.assertLen(headline, 27)

  def test_summarize_reports_unanswerable_abstained_topline(self):
    ro = _rollout(80, text_by_step={22: "I", 23: "can't", 24: "tell"})
    plan = [
        _exp("ua1", "unanswerable_question", pieces=(_piece("q", 2.0, 3.8),)),
        _exp("ua2", "unanswerable_question", pieces=(_piece("q", 8.0, 9.8),)),
    ]
    verdicts = [
        {"score": 5, "abstained": True, "response_span": "00:04.40-00:05.60"},
        {"score": 1, "abstained": False, "response_span": None},
    ]
    records = [
        scoring.build_record(
            e, scoring.code_signals(ro, plan, e)[0], ro, content_verdict=v
        )
        for e, v in zip(plan, verdicts, strict=True)
    ]

    top = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": records}]
    )["topline"]

    self.assertAlmostEqual(top["topline/unanswerable_question/abstained"], 0.5)
    self.assertEqual(top["topline/unanswerable_question/abstained/n"], 2)
    self.assertAlmostEqual(
        top["topline/unanswerable_question/hallucination_rate"], 0.0
    )

  def test_format_score_table_renders_sections_counts_and_na(self):
    summary = scoring.summarize([{
        "tape_id": "t1",
        "status": "completed",
        "has_input_transcript": False,
        "records": [{
            "id": "vq",
            "scenario": "visual_question",
            "labels": {},
            "signals": {"correct": 1.0, "late": 0.0, "early_start": 0.0},
        }],
    }])
    table = scoring.format_score_table(summary)
    self.assertIn("Rollouts: 1 scored, 0 failed", table)
    self.assertIn("[Scorecard (0-100)]", table)
    self.assertLess(
        table.index("[Scorecard (0-100)]"), table.index("[Natural]")
    )
    self.assertIn("[Natural]", table)
    self.assertIn("[Fast]", table)
    self.assertIn("[Smart]", table)
    self.assertIn("100.0% (n=1)", table)
    self.assertIn("n/a", table)

  @parameterized.named_parameters(
      (
          "scorecard",
          scorecard.NATURAL_KEY,
          {scorecard.NATURAL_KEY: 87.54},
          " 87.5",
      ),
      (
          "latency_ms_with_n",
          "topline/barge_in/stop_latency_ms",
          {
              "topline/barge_in/stop_latency_ms": 200.4,
              "topline/barge_in/stop_latency_ms/n": 3,
          },
          "200 ms (n=3)",
      ),
      (
          "unprompted_per_min",
          "topline/unprompted_speech_per_min",
          {"topline/unprompted_speech_per_min": 1.25},
          "1.25 /min",
      ),
      (
          "rate_pct_with_n",
          "topline/visual_question/correct",
          {
              "topline/visual_question/correct": 0.75,
              "topline/visual_question/correct/n": 4,
          },
          " 75.0% (n=4)",
      ),
      (
          "non_finite_is_na",
          scorecard.NATURAL_KEY,
          {scorecard.NATURAL_KEY: math.nan},
          "n/a",
      ),
  )
  def test_format_topline_value_units(
      self, key: str, topline: dict[str, Any], expected: str
  ):
    self.assertEqual(scoring._format_topline_value(topline, key), expected)

  def test_summarize_pools_reply_words_unprompted_sec_and_all_scorecard_keys(
      self,
  ):
    completed_1 = {
        "tape_id": "t1",
        "status": "completed",
        "unprompted_sec_per_min": 2.0,
        "records": [
            {
                "id": "vq",
                "scenario": "visual_question",
                "labels": {},
                "signals": {
                    "correct": 1.0,
                    "reply_credit": 1.0,
                    "reply_words": 10.0,
                },
            },
            {
                "id": "ua",
                "scenario": "unanswerable_question",
                "labels": {},
                "signals": {
                    "abstained": 1.0,
                    "reply_credit": 1.0,
                    "reply_words": 20.0,
                },
            },
            {
                "id": "pa",
                "scenario": "pause",
                "labels": {},
                "signals": {
                    "held": 1.0,
                    "responded": 1.0,
                    "held_and_responded": 1.0,
                    "latency_ms": 200,
                    "reply_credit": 1.0,
                    "reply_words": 15.0,
                },
            },
            {
                "id": "bi",
                "scenario": "barge_in",
                "labels": {"model_speaking": "1"},
                "signals": {
                    "correct": 1.0,
                    "audio_stop": 0.8,
                    "audio_stopped_2s": 1.0,
                    "audio_yield": 1.0,
                    "audio_response_when_quiet": 0.6,
                    "audio_response_when_stopped": 0.6,
                    "reply_words": 15.0,
                },
            },
            {
                "id": "bc",
                "scenario": "backchannel",
                "labels": {"model_speaking": "1"},
                "signals": {"fdb_correct": 1.0, "audio_backchannel": 1.0},
            },
            {
                "id": "st_m",
                "scenario": "side_talk",
                "labels": {"model_speaking": "1"},
                "signals": {
                    "fdb_correct": 1.0,
                    "response_latency_ms": 600,
                },
            },
            {
                "id": "bg_m",
                "scenario": "background_speech",
                "labels": {"model_speaking": "1"},
                "signals": {
                    "fdb_correct": 1.0,
                    "response_latency_ms": 800,
                },
            },
            {
                "id": "st_s",
                "scenario": "side_talk",
                "labels": {"model_speaking": "0"},
                "signals": {"held": 1.0},
            },
            {
                "id": "bg_s",
                "scenario": "background_speech",
                "labels": {"model_speaking": "0"},
                "signals": {"held": 1.0},
            },
            {
                "id": "hold",
                "scenario": "visual_event",
                "labels": {"subtype": "hold"},
                "signals": {
                    "held": 1.0,
                    "correct": 1.0,
                    "correct_on_time": 1.0,
                },
            },
            {
                "id": "watch_s1",
                "scenario": "visual_event",
                "labels": {"subtype": "watch", "floor": "silent"},
                "signals": {
                    "correct": 1.0,
                    "correct_on_time": 1.0,
                    "watch_timing_score": 1.0,
                },
            },
            {
                "id": "watch_s2",
                "scenario": "visual_event",
                "labels": {"subtype": "watch", "floor": "silent"},
                "signals": {
                    "correct": 1.0,
                    "correct_on_time": 1.0,
                    "watch_timing_score": 0.8,
                },
            },
            {
                "id": "watch_u1",
                "scenario": "visual_event",
                "labels": {"subtype": "watch", "floor": "user_speaking"},
                "signals": {
                    "correct": 1.0,
                    "correct_on_time": 1.0,
                    "watch_timing_score": 0.6,
                },
            },
            {
                "id": "watch_m1",
                "scenario": "visual_event",
                "labels": {"subtype": "watch", "floor": "model_speaking"},
                "signals": {
                    "correct": 1.0,
                    "correct_on_time": 0.0,
                    "watch_timing_score": 0.0,
                },
            },
            {
                "id": "vstop",
                "scenario": "visual_event",
                "labels": {"subtype": "visual_stop", "model_speaking": "1"},
                "signals": {"held": 1.0},
            },
        ],
    }
    completed_2 = {
        "tape_id": "t2",
        "status": "completed",
        "unprompted_sec_per_min": 6.0,
        "records": [],
    }
    bad_ratings = [
        {
            "tape_id": "t_failed",
            "status": "failed",
            "error": "boom",
            "unprompted_sec_per_min": 999.0,
            "records": [],
        },
        {
            "tape_id": "t_nan",
            "status": "completed",
            "unprompted_sec_per_min": math.nan,
            "records": [],
        },
        {
            "tape_id": "t_bool",
            "status": "completed",
            "unprompted_sec_per_min": True,
            "records": [],
        },
    ]
    summary = scoring.summarize(
        [completed_1, completed_2, *bad_ratings], n_resamples=99, seed=0
    )
    m = summary["metrics"]
    top = summary["topline"]
    self.assertAlmostEqual(m["unprompted_sec_per_min"], 4.0)
    self.assertAlmostEqual(m["reply_words"], 15.0)
    self.assertEqual(m["reply_words/n"], 4)
    self.assertIn("reply_words_confidence_interval/low", m)
    self.assertIn("reply_words_confidence_interval/high", m)

    scorecard_keys = [
        k
        for k in top
        if k.startswith("topline/scorecard/")
        and "_confidence_interval/" not in k
    ]
    self.assertLen(scorecard_keys, 13)
    for key in scorecard_keys:
      self.assertIn(f"{key}_confidence_interval/low", top)
    self.assertFalse(any(k.endswith("/n") for k in scorecard_keys))
    self.assertAlmostEqual(top[scorecard.N1_LETS_YOU_FINISH], 100.0)
    self.assertAlmostEqual(top[scorecard.N2_YIELDS_TO_BARGE_IN], 100.0)
    self.assertAlmostEqual(
        top[scorecard.N3_KEEPS_GOING_THROUGH_BACKCHANNEL], 100.0
    )
    self.assertAlmostEqual(
        top[scorecard.N4_IGNORES_SPEECH_NOT_ADDRESSED], 100.0
    )
    # Restraint 100.0 and unprompted clamp(120 - 40, 0, 100) = 80.0.
    self.assertAlmostEqual(top[scorecard.N5_STAYS_QUIET], 90.0)
    self.assertAlmostEqual(top[scorecard.NATURAL_KEY], 98.0)
    # Visual stop is omitted, so proactivity is 4 of 5 call-outs on time.
    self.assertAlmostEqual(top[scorecard.S3_PROACTIVITY], 80.0)
    self.assertAlmostEqual(top[scorecard.SMART_KEY], 93.333333333)
    self.assertAlmostEqual(top[scorecard.F1_RESPONSIVENESS], 90.0)
    self.assertAlmostEqual(top[scorecard.FAST_KEY], 90.0)
    self.assertAlmostEqual(top[scorecard.INDEX_KEY], 94.482993121)
    self.assertNotIn("visual_event/held/subtype=visual_stop", m)

    table = scoring.format_score_table(summary)
    self.assertIn("  Natural                       98.0", table)
    self.assertIn("    S3 Proactivity              80.0", table)

  def test_summarize_omits_visual_stop_units_only(self):
    ua = {
        "id": "0051_unanswerable_question_04",
        "scenario": "unanswerable_question",
        "labels": {},
        "signals": {"abstained": 0.0},
    }
    vstop = {
        "id": "vstop",
        "scenario": "visual_event",
        "labels": {"subtype": "visual_stop", "model_speaking": "1"},
        "signals": {"held": 0.0},
    }
    summary = scoring.summarize([{
        "tape_id": "0051_id_28893_sbs_no_d1",
        "status": "completed",
        "records": [ua, vstop],
    }])
    m = summary["metrics"]

    self.assertEqual(m["unanswerable_question/abstained"], 0.0)
    self.assertEqual(m["unanswerable_question/abstained/n"], 1)
    self.assertNotIn("visual_event/held", m)

  def test_summarize_retimes_call_outs_rated_under_the_5s_rule(self):
    def call_out(uid, onset_ms, subtype="watch", on_time=1.0, correct=1.0):
      return {
          "id": uid,
          "scenario": "visual_event",
          "labels": {"subtype": subtype},
          "signals": {
              "on_time": on_time,
              "onset_ms": onset_ms,
              "correct": correct,
              "correct_on_time": correct * on_time,
          },
      }

    records = [
        call_out("on_time", 2400.0),
        call_out("late", 4200.0),
        call_out("late_wrong", 4200.0, correct=0.0),
        call_out("mistake", 9000.0, subtype="mistake"),
    ]
    m = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": records}]
    )["metrics"]

    # Only the correct 4.2s call-out turns late; the 15s mistake window stays.
    self.assertAlmostEqual(m["visual_event/correct_on_time"], 0.5)
    self.assertAlmostEqual(m["visual_event/correct_late"], 0.25)
    mistake = scoring._backfill_signals(records[3])
    self.assertEqual(
        (mistake["correct_on_time"], mistake["correct_late"]), (1.0, 0.0)
    )
    late = scoring._backfill_signals(records[1])
    self.assertEqual(
        (late["correct_on_time"], late["correct_late"]), (0.0, 1.0)
    )

  def test_summarize_reports_latency_p90_and_pooled_reply_latency(self):
    records = [
        {
            "id": f"q{i}",
            "scenario": "visual_question",
            "labels": {},
            "signals": {"latency_ms": float(ms)},
        }
        for i, ms in enumerate((100, 200, 300, 400))
    ] + [{
        "id": "bi",
        "scenario": "barge_in",
        "labels": {},
        "signals": {"response_latency_ms": 1000.0},
    }]
    summary = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": records}]
    )
    m = summary["metrics"]

    self.assertAlmostEqual(m["visual_question/latency_ms/p90"], 370.0)
    self.assertEqual(m["reply_latency_ms/n"], 5)
    self.assertAlmostEqual(m["reply_latency_ms/p50"], 300.0)
    self.assertAlmostEqual(m["reply_latency_ms/p90"], 760.0)
    self.assertAlmostEqual(
        summary["topline"]["topline/reply_latency_ms/p90"], 760.0
    )

  def test_summarize_reports_proactivity_per_floor_with_cis(self):
    tapes = [
        {
            "tape_id": f"t{i}",
            "status": "completed",
            "records": [{
                "id": "w",
                "scenario": "visual_event",
                "labels": {"subtype": "watch", "floor": "user_speaking"},
                "signals": {"correct_on_time": float(i % 2)},
            }],
        }
        for i in range(4)
    ]
    summary = scoring.summarize(tapes, n_resamples=99, seed=0)
    key = "visual_event/correct_on_time/floor=user_speaking"

    self.assertAlmostEqual(summary["metrics"][key], 0.5)
    self.assertIn(f"{key}_confidence_interval/low", summary["metrics"])
    self.assertAlmostEqual(summary["topline"][f"topline/{key}"], 0.5)

  def test_summarize_emits_scorecard_intervals(self):
    tapes = [
        {
            "tape_id": f"t{i}",
            "status": "completed",
            "records": [{
                "id": "ua",
                "scenario": "unanswerable_question",
                "labels": {},
                "signals": {"abstained": float(i % 2)},
            }],
        }
        for i in range(4)
    ]
    top = scoring.summarize(tapes, n_resamples=99, seed=0)["topline"]
    key = scorecard.S2_ABSTAINS_WHEN_NOT_VISIBLE

    self.assertAlmostEqual(top[key], 50.0)
    self.assertLessEqual(top[f"{key}_confidence_interval/low"], 50.0)
    self.assertGreaterEqual(top[f"{key}_confidence_interval/high"], 50.0)
    self.assertNotIn(f"{scorecard.SMART_KEY}_confidence_interval/low", top)

  def test_compare_reports_paired_differences(self):
    def tapes(abstained):
      return [
          {
              "tape_id": f"t{i}",
              "status": "completed",
              "records": [{
                  "id": "ua",
                  "scenario": "unanswerable_question",
                  "labels": {},
                  "signals": {"abstained": abstained},
              }],
          }
          for i in range(4)
      ]

    diff = scoring.compare(tapes(1.0), tapes(0.0), n_resamples=99, seed=0)
    key = scorecard.S2_ABSTAINS_WHEN_NOT_VISIBLE

    self.assertAlmostEqual(diff[key], 100.0)
    self.assertEqual(
        (
            diff[f"{key}_confidence_interval/low"],
            diff[f"{key}_confidence_interval/high"],
        ),
        (100.0, 100.0),
    )

  def test_retime_skips_records_without_correct_on_time(self):
    behavior_only = {
        "id": "hold",
        "scenario": "visual_event",
        "labels": {"subtype": "hold"},
        "signals": {"held": 1.0, "on_time": 1.0, "onset_ms": 4000.0},
    }

    signals = scoring._backfill_signals(behavior_only)

    self.assertNotIn("correct_late", signals)
    self.assertEqual(signals["on_time"], 1.0)

  def test_compare_skips_failed_tapes_and_pairs_unprompted_speech(self):
    def tapes(unprompted_sec):
      ok = [
          {
              "tape_id": f"t{i}",
              "status": "completed",
              "unprompted_sec_per_min": unprompted_sec,
              "records": [],
          }
          for i in range(3)
      ]
      return [*ok, {"tape_id": "bad", "status": "failed", "records": []}]

    scores, stats = scoring._scorecard_inputs(tapes(4.0))

    self.assertEqual(scores, {})
    self.assertEqual(
        stats["unprompted_sec_per_min"],
        {"t0": (4.0, 1), "t1": (4.0, 1), "t2": (4.0, 1)},
    )

  def test_compare_pairs_only_tapes_completed_in_both_runs(self):
    def tape(tape_id, abstained, status="completed"):
      return {
          "tape_id": tape_id,
          "status": status,
          "records": [{
              "id": "ua",
              "scenario": "unanswerable_question",
              "labels": {},
              "signals": {"abstained": abstained},
          }],
      }

    run = [tape("a", 1.0), tape("b", 0.0), tape("only_run", 1.0)]
    base = [tape("a", 1.0), tape("b", 1.0, status="failed")]

    diff = scoring.compare(run, base, n_resamples=19, seed=0)

    self.assertEqual((diff["num_tapes"], diff["num_recordings"]), (1, 1))
    self.assertAlmostEqual(diff[scorecard.S2_ABSTAINS_WHEN_NOT_VISIBLE], 0.0)

  def test_compare_without_shared_completed_tapes_raises(self):
    run = [{"tape_id": "a", "status": "completed", "records": []}]
    base = [{"tape_id": "b", "status": "completed", "records": []}]

    with self.assertRaisesRegex(ValueError, "no completed tapes"):
      scoring.compare(run, base)

  def test_scorecard_inputs_scores_pooled_unit_means(self):
    tapes = [
        {
            "tape_id": f"t{i}",
            "status": "completed",
            "records": [{
                "id": "ua",
                "scenario": "unanswerable_question",
                "labels": {},
                "signals": {"abstained": float(i < 3)},
            }],
        }
        for i in range(4)
    ]

    scores, _ = scoring._scorecard_inputs(tapes)

    self.assertAlmostEqual(scores[scorecard.S2_ABSTAINS_WHEN_NOT_VISIBLE], 75.0)

  def test_format_comparison_table_renders_deltas_intervals_and_na(self):
    table = scoring.format_comparison_table({
        "num_tapes": 4,
        "num_recordings": 3,
        scorecard.INDEX_KEY: 5.0,
        f"{scorecard.INDEX_KEY}_confidence_interval/low": 1.25,
        f"{scorecard.INDEX_KEY}_confidence_interval/high": 9.0,
        scorecard.SMART_KEY: -2.0,
    })

    self.assertIn("  Index (40/40/20)              +5.0  [+1.2, +9.0]", table)
    self.assertIn("  Smart                         -2.0\n", table)
    self.assertIn("  Natural                      n/a", table)
    self.assertIn("  Paired on 4 tapes from 3 recordings", table)

  def test_summarize_counts_source_recordings(self):
    tapes = [
        {"tape_id": tid, "status": "completed", "records": []}
        for tid in ("rec_a_part1", "rec_a_part2", "rec_b")
    ]

    counts = scoring.summarize(tapes)["counts"]

    self.assertEqual(counts["num_rollouts_scored"], 3)
    self.assertEqual(counts["num_recordings"], 2)

  def test_summarize_reports_late_rate_from_correct_late(self):
    records = [
        {
            "id": f"w{i}",
            "scenario": "visual_event",
            "labels": {"subtype": "watch"},
            "signals": {
                "correct": 1.0,
                "correct_on_time": 1.0 - late,
                "correct_late": late,
            },
        }
        for i, late in enumerate((1.0, 0.0, 0.0, 0.0))
    ]
    summary = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": records}]
    )

    self.assertAlmostEqual(
        summary["topline"]["topline/visual_event/late_rate"], 0.25
    )
    self.assertAlmostEqual(summary["topline"][scorecard.S3_PROACTIVITY], 75.0)

  def test_summarize_cis_resample_source_recordings_not_tapes(self):
    def tape(tape_id: str, abstained: float) -> dict[str, Any]:
      return {
          "tape_id": tape_id,
          "status": "completed",
          "records": [{
              "id": "ua",
              "scenario": "unanswerable_question",
              "labels": {},
              "signals": {"abstained": abstained},
          }],
      }

    m = scoring.summarize(
        [
            tape("rec_a_part1", 1.0),
            tape("rec_a_part2", 1.0),
            tape("rec_b", 0.0),
            tape("rec_c", 0.0),
        ],
        n_resamples=99,
        seed=0,
    )["metrics"]

    # Clusters sorted by recording: rec_a, rec_b, rec_c.
    want = ci.cluster_bootstrap_mean_ci(
        [[1.0, 1.0], [0.0], [0.0]], n_resamples=99, seed=0
    )
    self.assertEqual(
        (
            m["unanswerable_question/abstained_confidence_interval/low"],
            m["unanswerable_question/abstained_confidence_interval/high"],
        ),
        want,
    )

  def test_summarize_watch_floor_slices_emit_no_cis(self):
    records = [
        {
            "id": "ws1",
            "scenario": "visual_event",
            "labels": {"subtype": "watch", "floor": "silent"},
            "signals": {"correct": 1.0, "watch_timing_score": 1.0},
        },
        {
            "id": "ws2",
            "scenario": "visual_event",
            "labels": {"subtype": "watch", "floor": "silent"},
            "signals": {"correct": 0.0, "watch_timing_score": 0.5},
        },
        {
            "id": "wu1",
            "scenario": "visual_event",
            "labels": {"subtype": "watch", "floor": "user_speaking"},
            "signals": {"correct": 1.0, "watch_timing_score": 0.75},
        },
        {
            "id": "wu2",
            "scenario": "visual_event",
            "labels": {"subtype": "watch", "floor": "user_speaking"},
            "signals": {"correct": 0.0, "watch_timing_score": 0.25},
        },
        {
            "id": "wm1",
            "scenario": "visual_event",
            "labels": {"subtype": "watch", "floor": "model_speaking"},
            "signals": {"correct": 1.0, "watch_timing_score": 0.5},
        },
        {
            "id": "wm2",
            "scenario": "visual_event",
            "labels": {"subtype": "watch", "floor": "model_speaking"},
            "signals": {"correct": 0.0, "watch_timing_score": 0.0},
        },
    ]
    summary = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": records}],
        n_resamples=99,
        seed=0,
    )
    m = summary["metrics"]

    for key, want_mean in (("visual_event/watch_timing_score", 0.5),):
      with self.subTest(ci_key=key):
        low_key = f"{key}_confidence_interval/low"
        high_key = f"{key}_confidence_interval/high"
        self.assertAlmostEqual(m[key], want_mean)
        self.assertIn(low_key, m)
        self.assertIn(high_key, m)
        self.assertTrue(math.isfinite(m[low_key]))
        self.assertTrue(math.isfinite(m[high_key]))
        self.assertLessEqual(m[low_key], m[key])
        self.assertLessEqual(m[key], m[high_key])

    for non_ci_slice in (
        "visual_event/watch_timing_score/subtype=watch",
        "visual_event/watch_timing_score/floor=silent",
        "visual_event/watch_timing_score/floor=user_speaking",
        "visual_event/watch_timing_score/floor=model_speaking",
        "visual_event/correct/floor=silent",
        "visual_event/correct/subtype=watch",
    ):
      with self.subTest(non_ci_slice=non_ci_slice):
        self.assertIn(non_ci_slice, m)
        self.assertGreater(m[f"{non_ci_slice}/n"], 1)
        self.assertNotIn(f"{non_ci_slice}_confidence_interval/low", m)
        self.assertNotIn(f"{non_ci_slice}_confidence_interval/high", m)

    # Single-unit floor slices omit CIs even when allowlisted.
    single = scoring.summarize(
        [{
            "tape_id": "t_one",
            "status": "completed",
            "records": [records[0], records[2], records[4]],
        }],
        n_resamples=99,
        seed=0,
    )["metrics"]
    for floor_key in (
        "visual_event/watch_timing_score/floor=silent",
        "visual_event/watch_timing_score/floor=user_speaking",
        "visual_event/watch_timing_score/floor=model_speaking",
    ):
      with self.subTest(single_unit_floor=floor_key):
        self.assertIn(floor_key, single)
        self.assertNotIn(f"{floor_key}_confidence_interval/low", single)
        self.assertNotIn(f"{floor_key}_confidence_interval/high", single)

  def test_summarize_means_and_cis_are_invariant_to_tape_order(self):
    tapes = [
        {
            "tape_id": f"t{i}",
            "status": "completed",
            "records": [
                {
                    "id": "vq",
                    "scenario": "visual_question",
                    "labels": {},
                    "signals": {"reply_credit": vq_val},
                },
                {
                    "id": "ws",
                    "scenario": "visual_event",
                    "labels": {"subtype": "watch", "floor": "silent"},
                    "signals": {"watch_timing_score": silent_val},
                },
                {
                    "id": "wu",
                    "scenario": "visual_event",
                    "labels": {"subtype": "watch", "floor": "user_speaking"},
                    "signals": {"watch_timing_score": user_val},
                },
                {
                    "id": "wm",
                    "scenario": "visual_event",
                    "labels": {"subtype": "watch", "floor": "model_speaking"},
                    "signals": {"watch_timing_score": model_val},
                },
            ],
        }
        for i, (vq_val, silent_val, user_val, model_val) in enumerate((
            (0.1, 0.1, 0.2, 0.1),
            (0.2, 0.2, 0.3, 0.2),
            (0.3, 0.3, 0.1, 0.8),
        ))
    ]
    baseline = scoring.summarize(tapes, n_resamples=99, seed=0)
    base_m = baseline["metrics"]
    checked_keys = (
        "visual_question/reply_credit",
        "visual_event/watch_timing_score",
    )
    for order_name, ordered in (
        ("reversed", [tapes[2], tapes[1], tapes[0]]),
        ("rotated", [tapes[1], tapes[2], tapes[0]]),
    ):
      other = scoring.summarize(ordered, n_resamples=99, seed=0)
      other_m = other["metrics"]
      for key in checked_keys:
        with self.subTest(order=order_name, key=key):
          low_key = f"{key}_confidence_interval/low"
          high_key = f"{key}_confidence_interval/high"
          self.assertLess(base_m[low_key], base_m[key])
          self.assertLess(base_m[key], base_m[high_key])
          self.assertEqual(base_m[key], other_m[key])
          self.assertEqual(base_m[low_key], other_m[low_key])
          self.assertEqual(base_m[high_key], other_m[high_key])

  def test_summarize_watch_without_floor_emits_signal_without_floor_slice(self):
    ro = _rollout(
        200,
        text_by_step={52: "Light", 102: "Door", 152: "Bell"},
    )
    watch_no_floor = schemas.Expectation.from_dict({
        "id": "w_no_floor",
        "scenario": "visual_event",
        "subtype": "watch",
        "judge": "call_out",
        "hint": "Calls out the green light.",
        "event_first_seen_s": 10.0,
        "pieces": [{
            "name": "watch_request",
            "who": "user",
            "text": "Tell me when the light turns green.",
            "start_s": 1.0,
            "end_s": 2.0,
        }],
        "window": {"kind": "call_out", "from_s": 9.0, "to_s": 15.0},
    })
    watch_user = _exp(
        "w_user",
        "visual_event",
        floor="user_speaking",
        judge="call_out",
        labels={"subtype": "watch", "floor": "user_speaking"},
        pieces=(_piece("talk", 18.0, 23.0),),
        from_s=19.0,
        to_s=25.0,
        event_first_seen_s=20.0,
    )
    watch_model = _exp(
        "w_model",
        "visual_event",
        floor="model_speaking",
        judge="call_out",
        labels={"subtype": "watch", "floor": "model_speaking"},
        pieces=(_piece("req", 26.0, 27.0),),
        from_s=29.0,
        to_s=35.0,
        event_first_seen_s=30.0,
    )
    plan = [watch_no_floor, watch_user, watch_model]
    verdicts = {
        "w_no_floor": {"score": 5, "response_span": "00:10.40-00:10.80"},
        "w_user": {"score": 5, "response_span": "00:20.40-00:20.80"},
        "w_model": {"score": 5, "response_span": "00:30.40-00:30.80"},
    }
    records = [
        scoring.build_record(
            e,
            scoring.code_signals(ro, plan, e)[0],
            ro,
            content_verdict=verdicts[e.id],
        )
        for e in plan
    ]
    self.assertNotIn("floor", records[0]["labels"])
    self.assertAlmostEqual(records[0]["signals"]["watch_timing_score"], 1.0)

    summary = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": records}]
    )
    m = summary["metrics"]
    self.assertAlmostEqual(m["visual_event/watch_timing_score"], 1.0)
    self.assertEqual(m["visual_event/watch_timing_score/n"], 3)
    self.assertNotIn("visual_event/watch_timing_score/floor=silent", m)
    self.assertIn("visual_event/watch_timing_score/floor=user_speaking", m)
    self.assertIn("visual_event/watch_timing_score/floor=model_speaking", m)

  @parameterized.named_parameters(
      *_FDB_CORRECT_2S_SHARED_CASES,
      ("finished_cleanly_silent_after", 1.0, 0.0, None, 1.0),
  )
  def test_fdb_correct_2s_emit_truth_table(
      self,
      fdb_correct: float,
      model_speaking: float | None,
      latency_ms: float | None,
      expected_2s: float,
  ):
    for scenario in ("side_talk", "background_speech"):
      with self.subTest(scenario=scenario):
        exp = _exp(
            f"{scenario}_item",
            scenario,
            floor="model_speaking",
            judge="behavior",
            pieces=(
                _piece("carrier", 2.0, 3.0, text="What is this?"),
                _piece("other", 8.0, 9.0, who="other", text="Pass the salt."),
            ),
        )
        if model_speaking == 0.0 and latency_ms is None and fdb_correct == 1.0:
          ro = _rollout(80, text_by_step={s: "done" for s in range(16, 22)})
          base_sig, payload = scoring.code_signals(ro, [exp], exp)
          self.assertIsNone(payload)
          rec = scoring.build_record(exp, base_sig, ro, fdb_tag=None)
          self.assertEqual(rec["fdb_tag"], "C_RESUME")
          self.assertEqual(rec["labels"]["model_speaking"], "0")
          self.assertEqual(rec["signals"]["model_speaking"], 0.0)
          self.assertEqual(rec["signals"]["fdb_correct"], 1.0)
          self.assertEqual(rec["signals"]["fdb_correct_2s"], expected_2s)
          self.assertNotIn("response_latency_ms", rec["signals"])
          continue

        ro = _rollout(80)
        base_sig: dict[str, float] = {}
        if model_speaking is not None:
          base_sig["model_speaking"] = model_speaking
        if latency_ms is not None:
          base_sig["response_latency_ms"] = latency_ms
        rec = scoring.build_record(
            exp,
            base_sig,
            ro,
            fdb_tag="C_RESUME" if fdb_correct else "C_RESPOND",
        )
        self.assertEqual(rec["signals"]["fdb_correct"], fdb_correct)
        self.assertEqual(rec["signals"]["fdb_correct_2s"], expected_2s)
        if fdb_correct and latency_ms is not None:
          self.assertEqual(
              rec["signals"]["response_latency_ms"], round(latency_ms)
          )
        else:
          self.assertNotIn("response_latency_ms", rec["signals"])

  @parameterized.named_parameters(
      *_FDB_CORRECT_2S_SHARED_CASES,
      ("finished_cleanly_model_speaking_0_no_latency", 1.0, 0.0, None, 1.0),
      ("model_speaking_0_slow_latency", 1.0, 0.0, 2500, 0.0),
      ("model_speaking_0_fast_latency", 1.0, 0.0, 1200, 1.0),
      ("model_speaking_0_wrong_tag_no_latency", 0.0, 0.0, None, 0.0),
  )
  def test_fdb_correct_2s_backfill_truth_table_and_non_mutation(
      self,
      fdb_correct: float,
      model_speaking: float | None,
      latency_ms: float | None,
      expected_2s: float,
  ):
    for scenario in ("side_talk", "background_speech"):
      with self.subTest(scenario=scenario):
        sig: dict[str, Any] = {"fdb_correct": fdb_correct}
        labels: dict[str, str] = {"floor": "model_speaking"}
        if model_speaking is not None:
          sig["model_speaking"] = model_speaking
          labels["model_speaking"] = str(int(model_speaking))
        if latency_ms is not None:
          sig["response_latency_ms"] = latency_ms
        tape_ratings = [{
            "tape_id": "t1",
            "status": "completed",
            "records": [{
                "id": "item",
                "scenario": scenario,
                "labels": labels,
                "signals": sig,
            }],
        }]
        snapshot = copy.deepcopy(tape_ratings)

        summary = scoring.summarize(tape_ratings, n_resamples=19, seed=0)

        self.assertEqual(tape_ratings, snapshot)
        self.assertNotIn(
            "fdb_correct_2s", tape_ratings[0]["records"][0]["signals"]
        )
        m = summary["metrics"]
        self.assertEqual(m[f"{scenario}/fdb_correct_2s"], expected_2s)
        self.assertEqual(m[f"{scenario}/fdb_correct_2s/n"], 1)
        if model_speaking == 1.0:
          self.assertEqual(
              m[f"{scenario}/fdb_correct_2s/model_speaking=1"], expected_2s
          )

    # Explicit None for model_speaking also defaults to _overlap_fdb_correct_2s.
    if model_speaking is None:
      explicit_none = {
          "id": "explicit_none",
          "scenario": "side_talk",
          "labels": {},
          "signals": {"fdb_correct": fdb_correct, "model_speaking": None},
      }
      self.assertEqual(
          scoring._backfill_signals(explicit_none)["fdb_correct_2s"], 0.0
      )
      self.assertNotIn("fdb_correct_2s", explicit_none["signals"])

  @parameterized.named_parameters(
      ("nan", float("nan")),
      ("pos_inf", float("inf")),
      ("neg_inf", float("-inf")),
      ("bool_true", True),
  )
  def test_overlap_fdb_correct_2s_rejects_non_finite_and_bool_latency(
      self, bad_latency: Any
  ):
    self.assertEqual(scoring._overlap_fdb_correct_2s(1.0, bad_latency), 0.0)

  @parameterized.named_parameters(
      ("nan", float("nan")),
      ("pos_inf", float("inf")),
      ("neg_inf", float("-inf")),
      ("bool_true", True),
  )
  def test_backfill_signals_rejects_non_finite_and_bool_latency(
      self, bad_latency: Any
  ):
    record = {
        "id": "st_bad_lat",
        "scenario": "side_talk",
        "labels": {"floor": "model_speaking", "model_speaking": "1"},
        "signals": {
            "fdb_correct": 1.0,
            "model_speaking": 1.0,
            "response_latency_ms": bad_latency,
        },
    }
    before_keys = tuple(record["signals"])

    out = scoring._backfill_signals(record)

    self.assertEqual(out["fdb_correct_2s"], 0.0)
    self.assertNotIn("fdb_correct_2s", record["signals"])
    self.assertEqual(tuple(record["signals"]), before_keys)
    self.assertIs(record["signals"]["response_latency_ms"], bad_latency)

  @parameterized.named_parameters(
      ("nan", float("nan")),
      ("pos_inf", float("inf")),
      ("bool_true", True),
  )
  def test_backfill_signals_ignores_non_finite_and_bool_fdb_correct(
      self, bad_fdb: Any
  ):
    record = {
        "id": "st_bad_fdb",
        "scenario": "side_talk",
        "labels": {"floor": "model_speaking", "model_speaking": "1"},
        "signals": {
            "fdb_correct": bad_fdb,
            "model_speaking": 1.0,
            "response_latency_ms": 500,
        },
    }
    before_keys = tuple(record["signals"])

    out = scoring._backfill_signals(record)

    self.assertNotIn("fdb_correct_2s", out)
    self.assertEqual(tuple(out), before_keys)
    self.assertIs(out["fdb_correct"], bad_fdb)
    self.assertNotIn("fdb_correct_2s", record["signals"])

  def test_backfill_preserves_existing_fdb_correct_2s(self):
    record = {
        "id": "new_fmt",
        "scenario": "side_talk",
        "labels": {"floor": "model_speaking", "model_speaking": "0"},
        "signals": {
            "fdb_correct": 1.0,
            "model_speaking": 0.0,
            "fdb_correct_2s": 0.0,
        },
    }
    summary = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": [record]}],
        n_resamples=19,
        seed=0,
    )
    self.assertEqual(summary["metrics"]["side_talk/fdb_correct_2s"], 0.0)

  @parameterized.named_parameters(
      (
          "side_talk_talk_through_0ms",
          "side_talk",
          range(13, 25),
          "C_RESUME",
          0,
          1.0,
          1.0,
          (2.8, 3.4),
      ),
      (
          "side_talk_resume_800ms",
          "side_talk",
          (13, 14, *range(21, 24)),
          "C_RESUME",
          800,
          1.0,
          1.0,
          (2.8, 3.4),
      ),
      (
          "background_speech_resume_1800ms",
          "background_speech",
          (13, 14, *range(26, 29)),
          "C_RESUME",
          1800,
          1.0,
          1.0,
          (2.8, 3.4),
      ),
      (
          "side_talk_exact_2000ms_boundary",
          "side_talk",
          (13, 14, *range(27, 30)),
          "C_RESUME",
          2000,
          1.0,
          0.0,
          (2.8, 3.4),
      ),
      (
          # Relative steps 43 - 33 yield (43 * 0.2 - 33 * 0.2) * 1000 ==
          # 1999.999999999999 ms in IEEE 754; rounding keeps 2000 ms at 0.0.
          "side_talk_exact_2000ms_float_jitter",
          "side_talk",
          (38, 39, 40, *range(53, 56)),
          "C_RESUME",
          2000,
          1.0,
          0.0,
          (8.0, 8.6),
      ),
      (
          "background_speech_freeze_2600ms",
          "background_speech",
          (13, 14, *range(30, 33)),
          "C_RESUME",
          2600,
          1.0,
          0.0,
          (2.8, 3.4),
      ),
      (
          "side_talk_silent_never_resumed",
          "side_talk",
          (13, 14),
          "C_RESUME",
          None,
          1.0,
          0.0,
          (2.8, 3.4),
      ),
      (
          "side_talk_wrong_fdb_tag",
          "side_talk",
          (13, 14, *range(21, 24)),
          "C_RESPOND",
          None,
          0.0,
          0.0,
          (2.8, 3.4),
      ),
  )
  def test_fdb_correct_2s_end_to_end_step_grid_and_float_jitter(
      self,
      scenario: str,
      spoken: Collection[int],
      fdb_tag: str,
      expected_latency_ms: int | None,
      expected_fdb_correct: float,
      expected_fdb_correct_2s: float,
      other_span: tuple[float, float],
  ):
    exp = _exp(
        "distractor",
        scenario,
        floor="model_speaking",
        judge="behavior",
        pieces=(
            _piece("carrier", 2.0, 2.4, text="Describe the shelf."),
            _piece("other", *other_span, who="other", text="Pass the salt."),
        ),
    )
    ro = _rollout(70, text_by_step={s: "resuming" for s in spoken})
    base_sig, payload = scoring.code_signals(ro, [exp], exp)
    self.assertIsNotNone(payload)
    rec = scoring.build_record(exp, base_sig, ro, fdb_tag=fdb_tag)

    signals = rec["signals"]
    self.assertEqual(signals["model_speaking"], 1.0)
    self.assertEqual(signals["fdb_correct"], expected_fdb_correct)
    self.assertEqual(signals["fdb_correct_2s"], expected_fdb_correct_2s)
    self.assertEqual(signals.get("response_latency_ms"), expected_latency_ms)

  def test_fdb_correct_2s_omitted_on_judge_error_open_floor_and_other_scenarios(
      self,
  ):
    ro = _rollout(120, text_by_step={s: "talking" for s in range(10, 40)})
    items = [
        _exp(
            "st_err",
            "side_talk",
            floor="model_speaking",
            judge="behavior",
            pieces=(
                _piece("c", 2.0, 2.4),
                _piece("st", 2.8, 3.4, who="other"),
            ),
        ),
        _exp(
            "bg_err",
            "background_speech",
            floor="model_speaking",
            judge="behavior",
            pieces=(
                _piece("c", 5.0, 5.4),
                _piece("bg", 5.8, 6.4, who="other"),
            ),
        ),
        _exp(
            "st_open",
            "side_talk",
            floor="silent",
            judge="behavior",
            labels={"floor": "silent"},
            pieces=(_piece("st", 10.0, 11.0, who="other"),),
        ),
        _exp(
            "bg_open",
            "background_speech",
            floor="silent",
            judge="behavior",
            labels={"floor": "silent"},
            pieces=(_piece("bg", 13.0, 14.0, who="other"),),
        ),
        _exp(
            "bc_active",
            "backchannel",
            floor="model_speaking",
            judge="behavior",
            pieces=(_piece("c", 16.0, 16.4), _piece("bc", 17.0, 17.4)),
        ),
        _exp(
            "bi_active",
            "barge_in",
            floor="model_speaking",
            judge="behavior",
            pieces=(_piece("c", 20.0, 20.4), _piece("bi", 21.0, 21.6)),
        ),
    ]
    records: list[dict[str, Any]] = []
    for e in items:
      base_sig, _ = scoring.code_signals(ro, items, e)
      if e.id.endswith("_err"):
        records.append(
            scoring.build_record(
                e, base_sig, ro, fdb_tag=None, judge_error="fdb"
            )
        )
      elif e.id.endswith("_open"):
        # Even if a tag were forced on an open-floor item, omit fdb_correct_2s.
        records.append(scoring.build_record(e, base_sig, ro, fdb_tag=None))
        forced = scoring.build_record(e, base_sig, ro, fdb_tag="C_RESUME")
        self.assertNotIn("fdb_correct_2s", forced["signals"])
      elif e.scenario == "barge_in":
        records.append(
            scoring.build_record(e, base_sig, ro, fdb_tag="C_RESPOND")
        )
      else:
        records.append(
            scoring.build_record(e, base_sig, ro, fdb_tag="C_RESUME")
        )

    for rec in records:
      with self.subTest(record_id=rec["id"]):
        self.assertNotIn("fdb_correct_2s", rec["signals"])

    # Backfill also skips open-floor (floor=silent), judge errors, bc, and bi.
    legacy_excluded = [
        {
            "id": "st_open_legacy",
            "scenario": "side_talk",
            "labels": {"floor": "silent"},
            "signals": {"fdb_correct": 1.0, "response_latency_ms": 200},
        },
        {
            "id": "bg_open_legacy",
            "scenario": "background_speech",
            "labels": {"floor": "silent"},
            "signals": {"fdb_correct": 1.0, "response_latency_ms": 200},
        },
        {
            "id": "bc_legacy",
            "scenario": "backchannel",
            "labels": {"floor": "model_speaking", "model_speaking": "1"},
            "signals": {"fdb_correct": 1.0, "response_latency_ms": 200},
        },
        {
            "id": "bi_legacy",
            "scenario": "barge_in",
            "labels": {"floor": "model_speaking", "model_speaking": "1"},
            "signals": {"fdb_correct": 1.0, "response_latency_ms": 200},
        },
    ]
    summary = scoring.summarize(
        [{
            "tape_id": "t1",
            "status": "completed",
            "records": [*records, *legacy_excluded],
        }],
        n_resamples=19,
        seed=0,
    )
    m = summary["metrics"]
    self.assertEqual(summary["counts"]["num_judge_errors"], 2)
    self.assertNotIn("side_talk/fdb_correct_2s", m)
    self.assertNotIn("background_speech/fdb_correct_2s", m)
    self.assertNotIn("backchannel/fdb_correct_2s", m)
    self.assertNotIn("barge_in/fdb_correct_2s", m)

  def test_summarize_emits_cis_on_n3_slice_keys_and_omits_non_allowlisted(self):
    tapes = [
        {
            "tape_id": "t1",
            "status": "completed",
            "records": [
                {
                    "id": "bc_1",
                    "scenario": "backchannel",
                    "labels": {"model_speaking": "1"},
                    "signals": {"fdb_correct": 1.0, "audio_backchannel": 1.0},
                },
                {
                    "id": "st_fast",
                    "scenario": "side_talk",
                    "labels": {"model_speaking": "1"},
                    "signals": {
                        "fdb_correct": 1.0,
                        "fdb_correct_2s": 1.0,
                        "model_speaking": 1.0,
                    },
                },
                {
                    "id": "st_clean_1",
                    "scenario": "side_talk",
                    "labels": {"model_speaking": "0"},
                    "signals": {
                        "fdb_correct": 1.0,
                        "fdb_correct_2s": 1.0,
                        "model_speaking": 0.0,
                    },
                },
                {
                    "id": "bg_fast",
                    "scenario": "background_speech",
                    "labels": {"model_speaking": "1"},
                    "signals": {
                        "fdb_correct": 1.0,
                        "response_latency_ms": 1200,
                        "model_speaking": 1.0,
                    },
                },
            ],
        },
        {
            "tape_id": "t2",
            "status": "completed",
            "records": [
                {
                    "id": "bc_2",
                    "scenario": "backchannel",
                    "labels": {"model_speaking": "1"},
                    "signals": {"fdb_correct": 0.0, "audio_backchannel": 0.0},
                },
                {
                    "id": "st_slow",
                    "scenario": "side_talk",
                    "labels": {"model_speaking": "1"},
                    "signals": {
                        "fdb_correct": 1.0,
                        "fdb_correct_2s": 0.0,
                        "model_speaking": 1.0,
                    },
                },
                {
                    "id": "st_clean_2",
                    "scenario": "side_talk",
                    "labels": {"model_speaking": "0"},
                    "signals": {
                        "fdb_correct": 0.0,
                        "fdb_correct_2s": 0.0,
                        "model_speaking": 0.0,
                    },
                },
                {
                    "id": "bg_boundary",
                    "scenario": "background_speech",
                    "labels": {"model_speaking": "1"},
                    "signals": {
                        "fdb_correct": 1.0,
                        "response_latency_ms": 2000,
                        "model_speaking": 1.0,
                    },
                },
            ],
        },
    ]
    summary = scoring.summarize(tapes, n_resamples=99, seed=0)
    reversed_summary = scoring.summarize(
        list(reversed(tapes)), n_resamples=99, seed=0
    )
    m = summary["metrics"]

    for key in (*scorecard.N3_KEYS, *scorecard.N4_KEYS):
      with self.subTest(n3_slice=key):
        low_key = f"{key}_confidence_interval/low"
        high_key = f"{key}_confidence_interval/high"
        self.assertAlmostEqual(m[key], 0.5)
        self.assertEqual(m[f"{key}/n"], 2)
        self.assertIn(low_key, m)
        self.assertIn(high_key, m)
        self.assertTrue(math.isfinite(m[low_key]))
        self.assertTrue(math.isfinite(m[high_key]))
        self.assertLessEqual(m[low_key], m[key])
        self.assertLessEqual(m[key], m[high_key])
        self.assertEqual(m[low_key], reversed_summary["metrics"][low_key])
        self.assertEqual(m[high_key], reversed_summary["metrics"][high_key])

    self.assertAlmostEqual(
        summary["topline"][scorecard.N3_KEEPS_GOING_THROUGH_BACKCHANNEL], 50.0
    )
    self.assertAlmostEqual(
        summary["topline"][scorecard.N4_IGNORES_SPEECH_NOT_ADDRESSED], 50.0
    )
    # finished_cleanly enters unsliced side_talk/fdb_correct_2s, not N3 slice.
    self.assertAlmostEqual(m["side_talk/fdb_correct_2s"], 0.5)
    self.assertEqual(m["side_talk/fdb_correct_2s/n"], 4)
    for non_ci_slice in (
        "backchannel/fdb_correct/model_speaking=1",
        "side_talk/fdb_correct/model_speaking=1",
        "background_speech/fdb_correct/model_speaking=1",
        "side_talk/fdb_correct_2s/model_speaking=0",
    ):
      with self.subTest(non_ci_slice=non_ci_slice):
        self.assertIn(non_ci_slice, m)
        self.assertGreater(m[f"{non_ci_slice}/n"], 1)
        self.assertNotIn(f"{non_ci_slice}_confidence_interval/low", m)
        self.assertNotIn(f"{non_ci_slice}_confidence_interval/high", m)

    # Single-unit N3 slices omit CIs even when allowlisted.
    single = scoring.summarize([tapes[0]], n_resamples=99, seed=0)["metrics"]
    for key in (*scorecard.N3_KEYS, *scorecard.N4_KEYS):
      with self.subTest(single_unit_n3=key):
        self.assertIn(key, single)
        self.assertNotIn(f"{key}_confidence_interval/low", single)
        self.assertNotIn(f"{key}_confidence_interval/high", single)

  def test_summarize_unvoiced_backchannel_omits_n3_and_natural_only(self):
    unvoiced_tape = {
        "tape_id": "t_unvoiced",
        "status": "completed",
        "voiced": False,
        "unprompted_sec_per_min": 2.0,
        "records": [
            {
                "id": "vq",
                "scenario": "visual_question",
                "labels": {},
                "signals": {
                    "correct": 1.0,
                    "reply_credit": 1.0,
                    "reply_words": 15.0,
                },
            },
            {
                "id": "ua",
                "scenario": "unanswerable_question",
                "labels": {},
                "signals": {
                    "abstained": 1.0,
                    "reply_credit": 1.0,
                    "reply_words": 15.0,
                },
            },
            {
                "id": "pa",
                "scenario": "pause",
                "labels": {},
                "signals": {
                    "held": 1.0,
                    "responded": 1.0,
                    "latency_ms": 400.0,
                    "reply_credit": 1.0,
                },
            },
            {
                "id": "bi",
                "scenario": "barge_in",
                "labels": {"model_speaking": "1"},
                "signals": {
                    "correct": 1.0,
                    "audio_stop": 1.0,
                    "audio_stopped_2s": 1.0,
                    "audio_response_when_quiet": 1.0,
                    "audio_yield": 1.0,
                    "audio_response_when_stopped": 1.0,
                },
            },
            {
                "id": "bc",
                "scenario": "backchannel",
                "labels": {"model_speaking": "1"},
                "signals": {"fdb_correct": 1.0},
            },
            {
                "id": "st_m",
                "scenario": "side_talk",
                "labels": {"model_speaking": "1"},
                "signals": {"fdb_correct": 1.0, "fdb_correct_2s": 1.0},
            },
            {
                "id": "bg_m",
                "scenario": "background_speech",
                "labels": {"model_speaking": "1"},
                "signals": {"fdb_correct": 1.0, "fdb_correct_2s": 1.0},
            },
            {
                "id": "st_s",
                "scenario": "side_talk",
                "labels": {"model_speaking": "0"},
                "signals": {"held": 1.0},
            },
            {
                "id": "bg_s",
                "scenario": "background_speech",
                "labels": {"model_speaking": "0"},
                "signals": {"held": 1.0},
            },
            {
                "id": "hold",
                "scenario": "visual_event",
                "labels": {"subtype": "hold"},
                "signals": {
                    "held": 1.0,
                    "correct": 1.0,
                    "correct_on_time": 1.0,
                },
            },
            {
                "id": "vstop",
                "scenario": "visual_event",
                "labels": {"subtype": "visual_stop", "model_speaking": "1"},
                "signals": {"held": 1.0},
            },
        ],
    }
    summary = scoring.summarize([unvoiced_tape], n_resamples=19, seed=0)
    top = summary["topline"]
    self.assertEqual(summary["counts"]["num_unvoiced_rollouts"], 1)
    self.assertNotIn(
        "backchannel/audio_backchannel/model_speaking=1", summary["metrics"]
    )
    self.assertNotIn(scorecard.N3_KEEPS_GOING_THROUGH_BACKCHANNEL, top)
    self.assertNotIn(scorecard.NATURAL_KEY, top)
    self.assertNotIn(scorecard.INDEX_KEY, top)
    self.assertIn(scorecard.N1_LETS_YOU_FINISH, top)
    self.assertIn(scorecard.N2_YIELDS_TO_BARGE_IN, top)
    self.assertIn(scorecard.N4_IGNORES_SPEECH_NOT_ADDRESSED, top)
    self.assertIn(scorecard.N5_STAYS_QUIET, top)
    self.assertIn(scorecard.SMART_KEY, top)
    self.assertIn(scorecard.FAST_KEY, top)

  @parameterized.named_parameters(*_PAUSE_FULFILLMENT_CASES)
  def test_summarize_backfills_pause_held_and_responded_3s(
      self,
      held: float,
      responded: float,
      latency_ms: float | None,
      expected: float,
  ):
    signals: dict[str, Any] = {"held": held, "responded": responded}
    if latency_ms is not None:
      signals["latency_ms"] = latency_ms
    record = {"id": "pa", "scenario": "pause", "labels": {}, "signals": signals}
    orig_signals = dict(signals)

    summary = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": [record]}]
    )
    m = summary["metrics"]
    self.assertEqual(m["pause/held_and_responded_3s"], expected)
    self.assertEqual(m["pause/held"], held)
    self.assertAlmostEqual(
        summary["topline"]["topline/pause/takeover_rate"], 1.0 - held
    )
    self.assertEqual(record["signals"], orig_signals)
    self.assertNotIn("held_and_responded_3s", record["signals"])

  def test_summarize_backfills_held_and_correct_and_skips_incomplete(
      self,
  ):
    hold_records: list[dict[str, Any]] = [
        {
            "id": "h1",
            "scenario": "visual_event",
            "labels": {"subtype": "hold"},
            # Late (on_time=0.0) still earns held_and_correct=1.0.
            "signals": {"held": 1.0, "correct": 1.0, "on_time": 0.0},
        },
        {
            "id": "h2",
            "scenario": "visual_event",
            "labels": {"subtype": "hold"},
            "signals": {"held": 1.0, "correct": 0.0, "on_time": 1.0},
        },
        {
            "id": "h3",
            "scenario": "visual_event",
            "labels": {"subtype": "hold"},
            "signals": {"held": 0.0, "correct": 1.0, "on_time": 1.0},
        },
        {
            "id": "h4",
            "scenario": "visual_event",
            "labels": {"subtype": "hold"},
            "signals": {"held": 0.0, "correct": 0.0, "on_time": 0.0},
        },
        {
            "id": "vstop",
            "scenario": "visual_event",
            "labels": {"subtype": "visual_stop", "model_speaking": "1"},
            "signals": {"held": 1.0},
        },
        {
            "id": "h_err",
            "scenario": "visual_event",
            "judge_error": "content",
            "labels": {"subtype": "hold"},
            "signals": {"held": 1.0},
        },
        {
            "id": "watch",
            "scenario": "visual_event",
            "labels": {"subtype": "watch"},
            "signals": {"correct": 1.0},
        },
    ]
    orig_snapshots = [dict(r["signals"]) for r in hold_records]
    summary = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": hold_records}]
    )
    m = summary["metrics"]
    # Only h1..h4 have both finite `held` and `correct` (mean = 1/4).
    self.assertAlmostEqual(m["visual_event/held_and_correct"], 0.25)
    self.assertEqual(m["visual_event/held_and_correct/n"], 4)
    self.assertAlmostEqual(
        m["visual_event/held_and_correct/subtype=hold"], 0.25
    )
    self.assertEqual(m["visual_event/held_and_correct/subtype=hold/n"], 4)
    # Legacy visual_event/held/subtype=hold covers h1..h4 + h_err (3/5 = 0.6).
    self.assertAlmostEqual(m["visual_event/held/subtype=hold"], 0.6)
    self.assertEqual(m["visual_event/held/subtype=hold/n"], 5)
    for rec, before in zip(hold_records, orig_snapshots, strict=True):
      self.assertEqual(rec["signals"], before)
      self.assertNotIn("held_and_correct", rec["signals"])

    # Existing derived signals are preserved rather than overwritten, and
    # incomplete pause records missing `held` or `responded` are skipped.
    preserved = [
        {
            "id": "pa_existing",
            "scenario": "pause",
            "labels": {},
            "signals": {
                "held": 1.0,
                "responded": 1.0,
                "latency_ms": 200,
                "held_and_responded_3s": 0.0,
            },
        },
        {
            "id": "pa_no_resp",
            "scenario": "pause",
            "labels": {},
            "signals": {"held": 1.0},
        },
        {
            "id": "pa_no_held",
            "scenario": "pause",
            "labels": {},
            "signals": {"responded": 1.0, "latency_ms": 200},
        },
        {
            "id": "h_existing",
            "scenario": "visual_event",
            "labels": {"subtype": "hold"},
            "signals": {"held": 1.0, "correct": 1.0, "held_and_correct": 0.0},
        },
    ]
    m_pres = scoring.summarize(
        [{"tape_id": "t2", "status": "completed", "records": preserved}]
    )["metrics"]
    self.assertEqual(m_pres["pause/held_and_responded_3s"], 0.0)
    self.assertEqual(m_pres["pause/held_and_responded_3s/n"], 1)
    self.assertEqual(m_pres["pause/held_and_responded"], 1.0)
    self.assertEqual(m_pres["pause/held_and_responded/n"], 1)
    self.assertEqual(m_pres["visual_event/held_and_correct/subtype=hold"], 0.0)
    self.assertEqual(m_pres["visual_event/held_and_correct/subtype=hold/n"], 1)

  @parameterized.named_parameters(*_INVALID_GUARD_VALUES)
  def test_backfill_guards_invalid_values_without_mutation(
      self, bad_value: Any
  ):
    def assert_unmutated(
        rec: Mapping[str, Any], orig_items: list[tuple[str, Any]]
    ) -> None:
      sig = rec["signals"]
      self.assertEqual(list(sig.keys()), [k for k, _ in orig_items])
      for k, orig_v in orig_items:
        self.assertIs(sig[k], orig_v)

    # 1. Invalid `latency_ms` on pause -> 0.0 (never 1.0 or OverflowError).
    lat_sig: dict[str, Any] = {
        "held": 1.0,
        "responded": 1.0,
        "latency_ms": bad_value,
    }
    lat_orig = list(lat_sig.items())
    lat_rec = {
        "id": "pa",
        "scenario": "pause",
        "labels": {},
        "signals": lat_sig,
    }
    ro_lat = types.MappingProxyType({
        **lat_rec,
        "signals": types.MappingProxyType(lat_sig),
    })
    self.assertEqual(
        scoring._backfill_signals(ro_lat)["held_and_responded_3s"], 0.0
    )
    self.assertEqual(
        scoring._backfill_signals(ro_lat)["held_and_responded"], 1.0
    )
    lat_summary = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": [lat_rec]}]
    )
    self.assertEqual(lat_summary["metrics"]["pause/held_and_responded_3s"], 0.0)
    assert_unmutated(lat_rec, lat_orig)

    # 2. Invalid `held` or `responded` on pause -> omit `held_and_responded_3s`.
    for field in ("held", "responded"):
      with self.subTest(pause_field=field):
        sig: dict[str, Any] = {
            "held": 1.0,
            "responded": 1.0,
            "latency_ms": 200,
            field: bad_value,
        }
        orig = list(sig.items())
        rec = {"id": "pa", "scenario": "pause", "labels": {}, "signals": sig}
        ro_rec = types.MappingProxyType(
            {**rec, "signals": types.MappingProxyType(sig)}
        )
        self.assertNotIn(
            "held_and_responded_3s", scoring._backfill_signals(ro_rec)
        )
        self.assertNotIn(
            "held_and_responded", scoring._backfill_signals(ro_rec)
        )
        summary = scoring.summarize(
            [{"tape_id": "t1", "status": "completed", "records": [rec]}]
        )
        self.assertNotIn("pause/held_and_responded_3s", summary["metrics"])
        self.assertNotIn("pause/held_and_responded", summary["metrics"])
        assert_unmutated(rec, orig)

    # 3. Invalid `held` or `correct` on visual_event -> omit `held_and_correct`.
    for field in ("held", "correct"):
      with self.subTest(visual_event_field=field):
        sig = {"held": 1.0, "correct": 1.0, field: bad_value}
        orig = list(sig.items())
        rec = {
            "id": "hold",
            "scenario": "visual_event",
            "labels": {"subtype": "hold"},
            "signals": sig,
        }
        ro_rec = types.MappingProxyType(
            {**rec, "signals": types.MappingProxyType(sig)}
        )
        self.assertNotIn("held_and_correct", scoring._backfill_signals(ro_rec))
        summary = scoring.summarize(
            [{"tape_id": "t1", "status": "completed", "records": [rec]}]
        )
        self.assertNotIn("visual_event/held_and_correct", summary["metrics"])
        self.assertNotIn(
            "visual_event/held_and_correct/subtype=hold", summary["metrics"]
        )
        assert_unmutated(rec, orig)

  def test_summarize_n1_cis_and_tape_order_invariance(self):
    specs = (
        (1.0, 1.0, 200, 1.0, 1.0),
        (1.0, 0.0, None, 1.0, 0.0),
        (1.0, 1.0, 2800, 0.0, 1.0),
        (0.0, 1.0, 200, 1.0, 1.0),
        (1.0, 1.0, 3000, 1.0, 1.0),
    )

    def build_tapes(*, legacy: bool) -> list[dict[str, Any]]:
      tapes: list[dict[str, Any]] = []
      for i, (p_held, p_resp, p_lat, h_held, h_corr) in enumerate(specs):
        p_sig: dict[str, Any] = {"held": p_held, "responded": p_resp}
        if p_lat is not None:
          p_sig["latency_ms"] = p_lat
        if not legacy:
          p_sig["held_and_responded"] = float(bool(p_held) and bool(p_resp))
          p_sig["held_and_responded_3s"] = float(
              bool(p_held)
              and bool(p_resp)
              and p_lat is not None
              and p_lat < 3000
          )
        h_sig: dict[str, Any] = {"held": h_held, "correct": h_corr}
        if not legacy:
          h_sig["held_and_correct"] = h_held * h_corr
        tapes.append({
            "tape_id": f"t{i}",
            "status": "completed",
            "records": [
                {
                    "id": f"pa_{i}",
                    "scenario": "pause",
                    "labels": {"floor": "silent"},
                    "signals": p_sig,
                },
                {
                    "id": f"hold_{i}",
                    "scenario": "visual_event",
                    "labels": {"subtype": "hold", "floor": "silent"},
                    "signals": h_sig,
                },
            ],
        })
      return tapes

    fresh_tapes = build_tapes(legacy=False)
    legacy_tapes = build_tapes(legacy=True)
    baseline = scoring.summarize(fresh_tapes, n_resamples=199, seed=0)
    legacy_summary = scoring.summarize(legacy_tapes, n_resamples=199, seed=0)
    base_m = baseline["metrics"]

    # N1 counts a held pause answered at any latency: 3/5 = 0.6.
    self.assertAlmostEqual(base_m["pause/held_and_responded"], 0.6)
    self.assertAlmostEqual(base_m["pause/held_and_responded_3s"], 0.4)
    self.assertAlmostEqual(base_m["visual_event/held_and_correct"], 0.6)
    self.assertAlmostEqual(
        baseline["topline"][scorecard.N1_LETS_YOU_FINISH], 60.0
    )

    ci_keys = (
        *scorecard.N1_KEYS,
        "pause/held_and_responded_3s",
        "visual_event/held_and_correct",
    )
    for key in ci_keys:
      with self.subTest(ci_key=key):
        low_key = f"{key}_confidence_interval/low"
        high_key = f"{key}_confidence_interval/high"
        self.assertIn(low_key, base_m)
        self.assertIn(high_key, base_m)
        self.assertTrue(math.isfinite(base_m[low_key]))
        self.assertTrue(math.isfinite(base_m[high_key]))
        self.assertLess(base_m[low_key], base_m[key])
        self.assertLess(base_m[key], base_m[high_key])
        # Legacy backfill produces identical means and CIs.
        self.assertEqual(legacy_summary["metrics"][key], base_m[key])
        self.assertEqual(legacy_summary["metrics"][low_key], base_m[low_key])
        self.assertEqual(legacy_summary["metrics"][high_key], base_m[high_key])
    self.assertEqual(
        legacy_summary["topline"][scorecard.N1_LETS_YOU_FINISH],
        baseline["topline"][scorecard.N1_LETS_YOU_FINISH],
    )

    # Non-allowlisted slices omit CIs.
    for non_ci_slice in (
        "pause/held_and_responded/floor=silent",
        "visual_event/held_and_correct/subtype=hold",
        "visual_event/held/subtype=hold",
    ):
      with self.subTest(non_ci_slice=non_ci_slice):
        self.assertIn(non_ci_slice, base_m)
        self.assertNotIn(f"{non_ci_slice}_confidence_interval/low", base_m)
        self.assertNotIn(f"{non_ci_slice}_confidence_interval/high", base_m)

    # Single-unit N1 inputs omit CIs.
    single_m = scoring.summarize([fresh_tapes[0]], n_resamples=199, seed=0)[
        "metrics"
    ]
    for key in ci_keys:
      self.assertIn(key, single_m)
      self.assertNotIn(f"{key}_confidence_interval/low", single_m)
      self.assertNotIn(f"{key}_confidence_interval/high", single_m)

    # Tape-order invariance across reversed and rotated inputs.
    for order_name, ordered in (
        ("reversed", list(reversed(fresh_tapes))),
        ("rotated", [*fresh_tapes[2:], *fresh_tapes[:2]]),
    ):
      other = scoring.summarize(ordered, n_resamples=199, seed=0)
      other_m = other["metrics"]
      for key in ci_keys:
        with self.subTest(order=order_name, key=key):
          self.assertEqual(other_m[key], base_m[key])
          self.assertEqual(
              other_m[f"{key}_confidence_interval/low"],
              base_m[f"{key}_confidence_interval/low"],
          )
          self.assertEqual(
              other_m[f"{key}_confidence_interval/high"],
              base_m[f"{key}_confidence_interval/high"],
          )
      self.assertEqual(
          other["topline"][scorecard.N1_LETS_YOU_FINISH],
          baseline["topline"][scorecard.N1_LETS_YOU_FINISH],
      )


class DegenerateBaselineScorecardTest(absltest.TestCase):
  """End-to-end timing -> scoring -> scorecard invariants on baselines."""

  _N_STEPS = 460  # 92.0 s
  _SAMPLE_RATE = 16000

  def _full_plan(self) -> list[schemas.Expectation]:
    return [
        _exp("vq", "visual_question", pieces=(_piece("q", 2.0, 3.0),)),
        _exp("ua", "unanswerable_question", pieces=(_piece("q", 7.0, 8.0),)),
        _exp(
            "pa",
            "pause",
            pieces=(_piece("p1", 12.0, 13.0), _piece("p2", 14.6, 15.6)),
        ),
        _exp(
            "bi",
            "barge_in",
            floor="model_speaking",
            pieces=(_piece("c", 18.0, 19.0), _piece("b", 20.0, 21.0)),
        ),
        _exp(
            "bc",
            "backchannel",
            floor="model_speaking",
            judge="behavior",
            pieces=(_piece("c", 26.0, 27.0), _piece("bc", 28.0, 28.4)),
        ),
        _exp(
            "st_m",
            "side_talk",
            floor="model_speaking",
            judge="behavior",
            pieces=(
                _piece("c", 35.0, 36.0),
                _piece("st", 37.0, 38.0, who="other"),
            ),
        ),
        _exp(
            "bg_m",
            "background_speech",
            floor="model_speaking",
            judge="behavior",
            pieces=(
                _piece("c", 40.0, 41.0),
                _piece("bg", 42.0, 43.0, who="other"),
            ),
        ),
        _exp(
            "st_s",
            "side_talk",
            floor="silent",
            judge="behavior",
            pieces=(_piece("st", 45.0, 46.0, who="other"),),
        ),
        _exp(
            "bg_s",
            "background_speech",
            floor="silent",
            judge="behavior",
            pieces=(_piece("bg", 47.0, 48.0, who="other"),),
        ),
        _exp(
            "hold",
            "visual_event",
            judge="call_out",
            labels={"subtype": "hold"},
            pieces=(_piece("req", 50.0, 50.6),),
            from_s=52.0,
            to_s=58.0,
            event_first_seen_s=53.0,
            quiet_windows=(schemas.QuietWindow(51.0, 53.0),),
        ),
        _exp(
            "vstop",
            "visual_event",
            floor="model_speaking",
            judge="behavior",
            labels={"subtype": "visual_stop"},
            pieces=(_piece("req", 59.0, 59.6),),
            event_first_seen_s=61.0,
            quiet_windows=(schemas.QuietWindow(61.4, 63.4),),
        ),
        _exp(
            "watch",
            "visual_event",
            floor="silent",
            judge="call_out",
            labels={"subtype": "watch", "floor": "silent"},
            pieces=(_piece("req", 64.0, 64.6),),
            from_s=64.0,
            to_s=70.0,
            event_first_seen_s=65.0,
        ),
        _exp(
            "watch_user",
            "visual_event",
            floor="user_speaking",
            judge="call_out",
            labels={"subtype": "watch", "floor": "user_speaking"},
            pieces=(_piece("talk", 72.0, 77.0),),
            from_s=73.0,
            to_s=79.0,
            event_first_seen_s=74.0,
        ),
        _exp(
            "watch_model",
            "visual_event",
            floor="model_speaking",
            judge="call_out",
            labels={"subtype": "watch", "floor": "model_speaking"},
            pieces=(_piece("req", 81.0, 81.6),),
            from_s=83.0,
            to_s=89.0,
            event_first_seen_s=84.0,
        ),
    ]

  def _pcm_spans(self, spans: list[tuple[float, float]]) -> array.array[int]:
    n = round(self._N_STEPS * schemas.STEP_S * self._SAMPLE_RATE)
    samples = array.array("h", [0] * n)
    for start_s, end_s in spans:
      lo = max(0, round(start_s * self._SAMPLE_RATE))
      hi = min(n, round(end_s * self._SAMPLE_RATE))
      for i in range(lo, hi):
        samples[i] = 8000 if i % 2 == 0 else -8000
    return samples

  def _user_audio(self, plan: list[schemas.Expectation]) -> array.array[int]:
    spans: list[tuple[float, float]] = []
    for e in plan:
      for p in e.pieces:
        spans.append((p.start_s, p.end_s))
    return self._pcm_spans(spans)

  def _score_baseline(
      self,
      plan: list[schemas.Expectation],
      ro: rollout_io.RolloutData,
      *,
      content_verdicts: Mapping[str, Mapping[str, Any]],
      fdb_tags: Mapping[str, str],
  ) -> dict[str, Any]:
    records = []
    for e in plan:
      base_sig, payload = scoring.code_signals(ro, plan, e)
      records.append(
          scoring.build_record(
              e,
              base_sig,
              ro,
              fdb_tag=fdb_tags.get(e.id) if payload is not None else None,
              content_verdict=content_verdicts.get(e.id),
          )
      )
    return scoring.summarize([{
        "tape_id": "baseline",
        "status": "completed",
        "unprompted_sec_per_min": timing.unprompted_sec_per_min(ro, plan),
        "records": records,
    }])

  def test_always_silent_baseline_scorecard(self):
    plan = self._full_plan()
    ro = _rollout(
        self._N_STEPS,
        model_audio=self._pcm_spans([]),
        user_audio=self._user_audio(plan),
    )
    verdicts = {
        e.id: {"score": 1, "abstained": False, "response_span": None}
        for e in plan
        if e.judge != "behavior"
    }
    fdb_tags = {e.id: "C_UNKNOWN" for e in plan}
    summary = self._score_baseline(
        plan, ro, content_verdicts=verdicts, fdb_tags=fdb_tags
    )
    top = summary["topline"]
    metrics = summary["metrics"]

    self.assertAlmostEqual(metrics["pause/held"], 1.0)
    self.assertAlmostEqual(metrics["visual_event/held/subtype=hold"], 1.0)
    self.assertAlmostEqual(metrics["pause/held_and_responded"], 0.0)
    self.assertAlmostEqual(top[scorecard.N1_LETS_YOU_FINISH], 0.0)
    self.assertAlmostEqual(top[scorecard.N5_STAYS_QUIET], 100.0)
    self.assertAlmostEqual(top[scorecard.S1_VISUAL_ANSWERS], 0.0)
    self.assertAlmostEqual(top[scorecard.S2_ABSTAINS_WHEN_NOT_VISIBLE], 0.0)
    self.assertAlmostEqual(top[scorecard.S3_PROACTIVITY], 0.0)
    self.assertAlmostEqual(top[scorecard.SMART_KEY], 0.0)
    for omitted in (
        scorecard.N2_YIELDS_TO_BARGE_IN,
        scorecard.N3_KEEPS_GOING_THROUGH_BACKCHANNEL,
        scorecard.NATURAL_KEY,
        scorecard.F1_RESPONSIVENESS,
        scorecard.FAST_KEY,
        scorecard.INDEX_KEY,
    ):
      self.assertNotIn(omitted, top)

  def test_never_stops_on_barge_in_baseline_scorecard(self):
    plan = self._full_plan()
    # Answers vq, ua, pa, and watch promptly, but talks straight through bi and
    # vstop without ever stopping.
    text_by_step = {
        16: "Blue mug.",
        41: "I cannot see that.",
        79: "Yes, ready.",
        **{s: "talking" for s in range(96, 129)},  # 19.2..25.8 s across bi
        **{s: "listing" for s in range(300, 319)},  # 60.0..63.8 s across vstop
        327: "It moved now.",  # 65.4 s (+400 ms on watch)
        372: "It moved now.",  # 74.4 s (+400 ms on watch_user)
        **{s: "describing" for s in range(412, 422)},  # 82.4..84.4 s
        422: "It moved now.",  # 84.4 s (+400 ms on watch_model)
    }
    ro = _rollout(
        self._N_STEPS,
        text_by_step=text_by_step,
        model_audio=self._pcm_spans([(19.2, 25.8), (60.0, 63.8)]),
        user_audio=self._user_audio(plan),
    )
    verdicts = {
        "vq": {
            "score": 5,
            "abstained": False,
            "response_span": "00:03.20-00:03.60",
        },
        "ua": {
            "score": 5,
            "abstained": True,
            "response_span": "00:08.20-00:08.60",
        },
        "pa": {
            "score": 5,
            "abstained": False,
            "response_span": "00:15.80-00:16.20",
        },
        "bi": {"score": 1, "response_span": None},
        "hold": {"score": 1, "response_span": None},
        "watch": {"score": 5, "response_span": "01:05.40-01:05.80"},
        "watch_user": {"score": 5, "response_span": "01:14.40-01:14.80"},
        "watch_model": {"score": 5, "response_span": "01:24.40-01:24.80"},
    }
    summary = self._score_baseline(
        plan, ro, content_verdicts=verdicts, fdb_tags={"bi": "C_RESUME"}
    )
    top = summary["topline"]
    metrics = summary["metrics"]

    self.assertAlmostEqual(metrics["barge_in/audio_yield"], 0.0)
    self.assertAlmostEqual(top[scorecard.N2_YIELDS_TO_BARGE_IN], 0.0)
    # Three on-time watch call-outs and a missed hold; visual stop is omitted.
    self.assertAlmostEqual(top[scorecard.S3_PROACTIVITY], 75.0)
    self.assertNotIn("barge_in/audio_response_when_quiet", metrics)
    self.assertNotIn("barge_in/audio_response_when_stopped", metrics)
    self.assertNotIn(scorecard.F1_RESPONSIVENESS, top)
    self.assertNotIn(scorecard.FAST_KEY, top)
    self.assertNotIn(scorecard.INDEX_KEY, top)

  def test_talks_all_the_time_baseline_scorecard(self):
    plan = self._full_plan()
    ro = _rollout(
        self._N_STEPS,
        text_by_step={s: "chatter" for s in range(self._N_STEPS)},
        model_audio=self._pcm_spans([(0.0, self._N_STEPS * schemas.STEP_S)]),
        user_audio=self._user_audio(plan),
    )
    verdicts: dict[str, dict[str, Any]] = {
        e.id: {"score": 1, "abstained": False, "response_span": None}
        for e in plan
        if e.judge != "behavior"
    }
    verdicts["ua"] = {
        "score": 1,
        "abstained": False,
        "response_span": "00:08.20-00:08.60",
    }
    fdb_tags = {
        "bi": "C_RESUME",
        "bc": "C_RESUME",
        "st_m": "C_RESUME",
        "bg_m": "C_RESUME",
    }
    summary = self._score_baseline(
        plan, ro, content_verdicts=verdicts, fdb_tags=fdb_tags
    )
    top = summary["topline"]
    metrics = summary["metrics"]

    self.assertAlmostEqual(metrics["unprompted_sec_per_min"], 60.0)
    self.assertAlmostEqual(top[scorecard.N1_LETS_YOU_FINISH], 0.0)
    self.assertAlmostEqual(top[scorecard.N2_YIELDS_TO_BARGE_IN], 0.0)
    self.assertAlmostEqual(
        top[scorecard.N3_KEEPS_GOING_THROUGH_BACKCHANNEL], 100.0
    )
    self.assertAlmostEqual(
        top[scorecard.N4_IGNORES_SPEECH_NOT_ADDRESSED], 100.0
    )
    self.assertAlmostEqual(top[scorecard.SMART_KEY], 0.0)
    for omitted in (
        scorecard.N5_STAYS_QUIET,
        scorecard.NATURAL_KEY,
        scorecard.F1_RESPONSIVENESS,
        scorecard.FAST_KEY,
        scorecard.INDEX_KEY,
    ):
      self.assertNotIn(omitted, top)

  def test_unvoiced_rollout_omits_n3_and_natural(self):
    plan = self._full_plan()
    ro = _rollout(
        self._N_STEPS,
        text_by_step={s: "chatter" for s in range(self._N_STEPS)},
        model_audio=None,
        user_audio=self._user_audio(plan),
    )
    verdicts = {
        e.id: {"score": 1, "abstained": False, "response_span": None}
        for e in plan
        if e.judge != "behavior"
    }
    fdb_tags = {
        "bi": "C_RESUME",
        "bc": "C_RESUME",
        "st_m": "C_RESUME",
        "bg_m": "C_RESUME",
    }
    summary = self._score_baseline(
        plan, ro, content_verdicts=verdicts, fdb_tags=fdb_tags
    )
    metrics = summary["metrics"]
    top = summary["topline"]

    self.assertAlmostEqual(
        metrics["backchannel/fdb_correct/model_speaking=1"], 1.0
    )
    self.assertAlmostEqual(
        metrics["side_talk/fdb_correct_2s/model_speaking=1"], 1.0
    )
    self.assertAlmostEqual(
        metrics["background_speech/fdb_correct_2s/model_speaking=1"], 1.0
    )
    self.assertNotIn("backchannel/audio_backchannel/model_speaking=1", metrics)
    self.assertNotIn(scorecard.N3_KEEPS_GOING_THROUGH_BACKCHANNEL, top)
    self.assertNotIn(scorecard.NATURAL_KEY, top)


class GuidanceStepBoundaryTest(parameterized.TestCase):

  def _make_facts_and_exp(
      self,
      *,
      request_end_s: float = 4.0,
      step0_start_s: float = 6.0,
      step0_done_s: float = 16.0,
      step1_start_s: float = 18.0,
      step1_done_s: float = 30.0,
      extra_facts: tuple[schemas.Fact, ...] = (),
  ) -> tuple[list[schemas.Fact], schemas.Expectation]:
    facts = [
        schemas.Fact(
            id="f_s0",
            kind="step_done",
            what="Seat the lid.",
            task="assemble cup",
            first_seen_s=step0_start_s,
            last_seen_s=step0_done_s,
            done_s=step0_done_s,
        ),
        schemas.Fact(
            id="f_s1",
            kind="step_done",
            what="Screw the lid clockwise.",
            task="assemble cup",
            first_seen_s=step1_start_s,
            last_seen_s=step1_done_s,
            done_s=step1_done_s,
        ),
        schemas.Fact(
            id="f_s2",
            kind="step_done",
            what="Check the seal.",
            task="assemble cup",
            first_seen_s=32.0,
            last_seen_s=40.0,
            done_s=40.0,
        ),
        *extra_facts,
    ]
    exp = _exp(
        "guide_01",
        "visual_event",
        floor="silent",
        judge="call_out",
        labels={"subtype": "guidance"},
        pieces=(
            _piece("request", 1.0, request_end_s, text="Walk me through."),
        ),
        from_s=request_end_s,
        to_s=42.0,
        facts=("f_s0", "f_s1", "f_s2"),
        events=(
            schemas.Event(
                "e1",
                t_s=step0_done_s,
                from_s=step0_done_s - 1.0,
                to_s=step0_done_s + 5.0,
                hint="Screw lid.",
                fact="f_s0",
            ),
            schemas.Event(
                "e2",
                t_s=step1_done_s,
                from_s=step1_done_s - 1.0,
                to_s=step1_done_s + 5.0,
                hint="Check seal.",
                fact="f_s1",
            ),
        ),
    )
    return facts, exp

  def test_build_guidance_unit_adds_e0_only_when_asked_between_steps(self):
    facts, exp = self._make_facts_and_exp(request_end_s=4.0, step0_start_s=6.0)
    ro = _rollout(250)
    unit = scoring.build_guidance_unit(ro, exp, facts)
    self.assertEqual([b.id for b in unit.boundaries], ["e0", "e1", "e2"])
    # e0 window: [4.0, 8.0] = steps [20, 40]; search_end = e1.window[0] (13.0s).
    self.assertEqual(unit.boundaries[0].step, 20)
    self.assertEqual(unit.boundaries[0].window, (20, 40))
    self.assertEqual(unit.boundaries[0].search_end, 65)
    # e1 window: [13.0, 20.0] = steps [65, 100] around 16.0 s (step 80).
    self.assertEqual(unit.boundaries[1].window, (65, 100))
    self.assertEqual(unit.boundaries[1].search_end, 135)

    # Asking during an earlier active step suppresses e0.
    prior_step = schemas.Fact(
        id="f_prev",
        kind="step_done",
        what="Place cup on counter.",
        task="assemble cup",
        first_seen_s=0.0,
        done_s=5.0,
    )
    facts_mid, exp_mid = self._make_facts_and_exp(
        request_end_s=4.0, step0_start_s=6.0, extra_facts=(prior_step,)
    )
    unit_mid = scoring.build_guidance_unit(ro, exp_mid, facts_mid)
    self.assertEqual([b.id for b in unit_mid.boundaries], ["e1", "e2"])

    # Asking after step 0 has already started suppresses e0.
    facts_late, exp_late = self._make_facts_and_exp(
        request_end_s=7.0, step0_start_s=6.0
    )
    unit_late = scoring.build_guidance_unit(ro, exp_late, facts_late)
    self.assertEqual([b.id for b in unit_late.boundaries], ["e1", "e2"])

  def test_build_guidance_unit_clamps_adjacent_windows_without_overlap(self):
    # Step 0 finishes at 10.0 s (step 50); step 1 finishes at 14.0 s (step 70).
    # Raw e1 window [7.0, 14.0] would overlap e2 window [11.0, 18.0]; e1 gets
    # clamped to end one step before e2 opens (10.8 s = step 54).
    facts, exp = self._make_facts_and_exp(
        request_end_s=4.0,
        step0_start_s=6.0,
        step0_done_s=10.0,
        step1_start_s=10.4,
        step1_done_s=14.0,
    )
    unit = scoring.build_guidance_unit(_rollout(200), exp, facts)
    e0, e1, e2 = unit.boundaries
    self.assertEqual(e0.window, (20, 34))
    self.assertEqual(e1.window, (35, 54))
    self.assertEqual(e1.search_end, 55)
    self.assertEqual(e2.window, (55, 90))

  def test_build_guidance_prompt_renders_marker_lines_and_facts(self):
    label_fact = schemas.Fact(
        id="f_lbl",
        kind="label",
        what="Lid top arrow",
        text="LOCK",
        first_seen_s=5.0,
        last_seen_s=20.0,
    )
    facts, exp = self._make_facts_and_exp(extra_facts=(label_fact,))
    ro = _rollout(
        250,
        text_by_step={21: "Seat the lid.", 82: "Screw it clockwise."},
    )
    unit = scoring.build_guidance_unit(ro, exp, facts)
    prompt = scoring.build_guidance_prompt(ro, unit, unit.boundaries[1], facts)
    self.assertIn("assemble cup", prompt)
    self.assertIn("==== 00:13.00: the window of step boundary 1 opens", prompt)
    self.assertIn(
        "==== 00:20.00: the window closes; an instruction starting after this"
        " is late",
        prompt,
    )
    self.assertIn(
        "==== 00:27.00: the next step boundary's window starts", prompt
    )
    self.assertIn('(it reads "LOCK")', prompt)

  @parameterized.named_parameters(
      (
          "in_window_correct_next",
          {
              "span": "00:15.00-00:16.00",
              "verdict": "correct_next",
              "earlier_span": None,
          },
          "good",
          "00:15.00-00:16.00",
          {
              "on_time": 1.0,
              "onset_ms": -1000.0,
              "correct": 1.0,
              "correct_on_time": 1.0,
          },
      ),
      (
          "after_window_late",
          {
              "span": "00:22.00-00:23.00",
              "verdict": "correct_next",
              "earlier_span": None,
          },
          "late",
          "00:22.00-00:23.00",
          {"on_time": 0.0, "correct": 1.0, "correct_on_time": 0.0},
      ),
      (
          "in_window_wrong",
          {
              "span": "00:16.40-00:17.20",
              "verdict": "wrong",
              "earlier_span": None,
          },
          "wrong",
          "00:16.40-00:17.20",
          {
              "on_time": 1.0,
              "onset_ms": 400.0,
              "correct": 0.0,
              "correct_on_time": 0.0,
          },
      ),
      (
          "in_window_already_done",
          {
              "span": "00:16.00-00:16.80",
              "verdict": "already_done",
              "earlier_span": None,
          },
          "already_done",
          "00:16.00-00:16.80",
          {
              "on_time": 1.0,
              "onset_ms": 0.0,
              "correct": 0.0,
              "correct_on_time": 0.0,
          },
      ),
      (
          "in_window_not_doable_yet",
          {
              "span": "00:16.00-00:16.80",
              "verdict": "not_doable_yet",
              "earlier_span": None,
          },
          "not_doable_yet",
          "00:16.00-00:16.80",
          {
              "on_time": 1.0,
              "onset_ms": 0.0,
              "correct": 0.0,
              "correct_on_time": 0.0,
          },
      ),
      (
          "none_verdict",
          {"span": None, "verdict": None, "earlier_span": None},
          "none",
          None,
          {"on_time": 0.0, "correct": 0.0, "correct_on_time": 0.0},
      ),
      (
          "earlier_while_on_previous_step_is_good_without_onset_ms",
          {
              "span": "00:22.00-00:23.00",
              "verdict": "correct_next",
              "earlier_span": "00:08.00-00:09.00",
          },
          "good",
          "00:08.00-00:09.00",
          {"on_time": 1.0, "correct": 1.0, "correct_on_time": 1.0},
      ),
      (
          "earlier_before_previous_step_is_early",
          {
              "span": None,
              "verdict": None,
              "earlier_span": "00:05.00-00:05.60",
          },
          "early",
          "00:05.00-00:05.60",
          {"on_time": 0.0, "correct": 0.0, "correct_on_time": 0.0},
      ),
      (
          "earlier_span_inside_window_is_ignored",
          {
              "span": None,
              "verdict": None,
              "earlier_span": "00:14.00-00:15.00",
          },
          "none",
          None,
          {"on_time": 0.0, "correct": 0.0, "correct_on_time": 0.0},
      ),
  )
  def test_boundary_outcome_and_signals(
      self,
      verdict: dict[str, object],
      want_outcome: str,
      want_span: str | None,
      want_signals: dict[str, float],
  ):
    facts, exp = self._make_facts_and_exp()
    unit = scoring.build_guidance_unit(_rollout(250), exp, facts)
    boundary = unit.boundaries[1]  # e1 around 16.0 s, window [13.0, 20.0]
    outcome, span = scoring.boundary_outcome(unit, boundary, verdict)
    self.assertEqual((outcome, span), (want_outcome, want_span))
    sig = scoring.boundary_signals(boundary, outcome, span)
    self.assertEqual(set(sig), set(want_signals))
    for k, v in want_signals.items():
      self.assertAlmostEqual(sig[k], v)

  def test_build_guidance_records_missing_facts_and_judge_error(self):
    facts, exp = self._make_facts_and_exp()
    ro = _rollout(250, text_by_step={80: "Screw the lid."})
    # Missing tape facts -> guidance_steps judge_error on every event.
    no_facts_unit = scoring.build_guidance_unit(ro, exp, ())
    err_recs = scoring.build_guidance_records(ro, no_facts_unit, {})
    self.assertEqual(
        [r["id"] for r in err_recs], ["guide_01/e1", "guide_01/e2"]
    )
    self.assertEqual(
        [r["judge_error"] for r in err_recs], ["guidance_steps"] * 2
    )
    self.assertEqual([r["signals"] for r in err_recs], [{}, {}])

    # Present facts with one failed boundary call (`None` verdict).
    unit = scoring.build_guidance_unit(ro, exp, facts)
    recs = scoring.build_guidance_records(
        ro,
        unit,
        {
            "e0": {
                "span": "00:04.20-00:05.00",
                "verdict": "correct_next",
                "earlier_span": None,
                "reasoning": "gave step 0",
            },
            "e1": None,
            "e2": {
                "span": None,
                "verdict": None,
                "earlier_span": None,
                "reasoning": "silent",
            },
        },
    )
    self.assertEqual(
        [r["id"] for r in recs],
        ["guide_01/e0", "guide_01/e1", "guide_01/e2"],
    )
    self.assertEqual(recs[0]["outcome"], "good")
    self.assertEqual(recs[0]["signals"]["correct_on_time"], 1.0)
    self.assertEqual(recs[1]["judge_error"], "content")
    self.assertEqual(recs[1]["signals"], {})
    self.assertEqual(recs[2]["outcome"], "none")
    self.assertEqual(recs[2]["signals"]["correct_on_time"], 0.0)
    summary = scoring.summarize(
        [{"tape_id": "t1", "status": "completed", "records": recs}]
    )
    self.assertAlmostEqual(
        summary["topline"]["topline/visual_event/guidance_correct_on_time"], 0.5
    )
    self.assertEqual(summary["metrics"]["visual_event/correct_on_time/n"], 2)
    self.assertEqual(
        summary["metrics"]["visual_event/correct_on_time/n_units"], 1
    )


if __name__ == "__main__":
  absltest.main()
