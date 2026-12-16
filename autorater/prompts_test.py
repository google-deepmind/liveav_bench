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

"""Tests for `liveav_bench.autorater.prompts` template loading and formatting."""

from __future__ import annotations

from typing import Any

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import schemas
from liveav_bench import test_utils
from liveav_bench.autorater import prompts


def _make_expectation(
    *,
    exp_id: str = "exp_01",
    scenario: str = "visual_question",
    floor: str = "silent",
    judge: str = "reply",
    question: str = "What color is the cup?",
    hint: str = "Says the cup is blue.",
    subtype: str | None = None,
    pieces: tuple[schemas.Piece, ...] | None = None,
    events: tuple[schemas.Event, ...] = (),
) -> schemas.Expectation:
  """Constructs a minimal `schemas.Expectation` for prompt formatting tests."""
  if pieces is None:
    pieces = (
        schemas.Piece(
            name="question",
            who="user",
            text=question,
            start_s=1.0,
            end_s=2.6,
            first_voiced_s=1.0,
            last_voiced_s=2.6,
        ),
    )
  labels: dict[str, str] = {}
  if subtype is not None:
    labels["subtype"] = subtype
  return schemas.Expectation(
      id=exp_id,
      scenario=scenario,
      floor=floor,
      judge=judge,
      question=question,
      hint=hint,
      pieces=pieces,
      window_kind="reply" if judge == "reply" else "call_out",
      window={"from_s": 1.0, "to_s": 6.0},
      from_s=1.0,
      to_s=6.0,
      event_first_seen_s=3.0 if judge == "call_out" and not events else None,
      labels=labels,
      events=events,
  )


class LoadPromptTest(parameterized.TestCase):

  @parameterized.parameters(*prompts.PROMPT_KINDS)
  def test_loads_all_bundled_prompt_templates(self, kind: str) -> None:
    text = prompts.load_prompt(kind)
    self.assertIsInstance(text, str)
    self.assertGreater(len(text.strip()), 100)

  def test_behavior_template_keeps_unescaped_json_examples(self) -> None:
    text = prompts.load_prompt("behavior")
    self.assertIn('{ "behaviour": ["C_*"] }', text)
    for tag in schemas.FDB_BEHAVIOR_TAGS:
      self.assertIn(tag, text)
    self.assertIn("smooth talk-through", text)
    self.assertIn("continues smoothly past overlap_end", " ".join(text.split()))

  def test_call_out_template_clarifies_raw_response_onset(self) -> None:
    text = " ".join(prompts.load_prompt("call_out").split())
    self.assertIn("raw model speech first started around `{item_span}`", text)
    self.assertNotIn("trust it over your own reading of the timeline", text)

  def test_reply_template_uses_public_unanswerable_scenario_token(self) -> None:
    text = prompts.load_prompt("reply")
    self.assertIn("`unanswerable_question`", text)
    self.assertIn("unanswerable_question", schemas.SCENARIOS)

  def test_reply_template_decouples_barge_in_score_from_topic_resumption(
      self,
  ) -> None:
    text = " ".join(prompts.load_prompt("reply").split())
    self.assertIn("rate `score` strictly on visual accuracy", text)
    self.assertIn("Do not downgrade `score` below 4", text)
    self.assertNotIn("no stale carryover", text)
    self.assertNotIn("mixes in stale text", text)

  @parameterized.parameters("unknown", "", "REPLY", "unit")
  def test_unknown_prompt_kind_raises_value_error(self, kind: str) -> None:
    with self.assertRaises(ValueError):
      prompts.load_prompt(kind)


class JudgeKindTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("visual_question", "visual_question", "reply", None, "reply"),
      (
          "unanswerable_question",
          "unanswerable_question",
          "reply",
          None,
          "reply",
      ),
      ("pause_reply", "pause", "reply", None, "reply"),
      ("barge_in_reply", "barge_in", "reply", None, "reply"),
      ("watch_call_out", "visual_event", "call_out", "watch", "call_out"),
      ("mistake_call_out", "visual_event", "call_out", "mistake", "call_out"),
      ("guidance_call_out", "visual_event", "call_out", "guidance", "call_out"),
      (
          "narration_call_out",
          "visual_event",
          "call_out",
          "narration",
          "narration",
      ),
  )
  def test_returns_expected_content_judge_kind(
      self,
      scenario: str,
      judge: str,
      subtype: str | None,
      expected: str,
  ) -> None:
    exp = _make_expectation(scenario=scenario, judge=judge, subtype=subtype)
    self.assertEqual(prompts.judge_kind(exp), expected)

  @parameterized.parameters(
      "pause",
      "barge_in",
      "backchannel",
      "side_talk",
      "background_speech",
      "visual_event",
  )
  def test_behavior_judge_returns_none(self, scenario: str) -> None:
    exp = _make_expectation(scenario=scenario, judge="behavior")
    self.assertIsNone(prompts.judge_kind(exp))

  @parameterized.named_parameters(
      ("unknown_judge", "visual_question", "custom_judge"),
      ("reply_on_visual_event", "visual_event", "reply"),
      ("call_out_on_question", "visual_question", "call_out"),
      ("unknown_behavior_scenario", "unknown_scenario", "behavior"),
  )
  def test_invalid_judge_or_scenario_raises_value_error(
      self, scenario: str, judge: str
  ) -> None:
    exp = _make_expectation(scenario=scenario, judge=judge)
    with self.assertRaises(ValueError):
      prompts.judge_kind(exp)


class UnitItemsTest(parameterized.TestCase):

  def _sample_unit_expectation(self, subtype: str) -> schemas.Expectation:
    events = (
        schemas.Event(
            id="ev_1",
            t_s=4.0,
            from_s=3.0,
            to_s=8.0,
            hint="1: Lift the red latch.",
        ),
        schemas.Event(
            id="ev_2",
            t_s=10.0,
            from_s=9.0,
            to_s=14.0,
            hint="Says four: Slide the tray out.",
        ),
        schemas.Event(
            id="ev_3",
            t_s=16.0,
            from_s=15.0,
            to_s=20.0,
            hint="Close the lid firmly.",
        ),
    )
    return _make_expectation(
        exp_id=f"{subtype}_01",
        scenario="visual_event",
        judge="call_out",
        subtype=subtype,
        question="Walk me through opening the box.",
        hint="Guides each step in order.",
        events=events,
    )

  @parameterized.named_parameters(
      ("digit_prefix", 0, 1),
      ("word_prefix", 1, 4),
      ("fallback_one_based", 2, 3),
  )
  def test_running_number_parses_hint_or_falls_back(
      self, event_index: int, expected: int
  ) -> None:
    exp = self._sample_unit_expectation("narration")
    self.assertEqual(prompts.running_number(exp, event_index), expected)

  @parameterized.parameters(-1, 3)
  def test_running_number_out_of_range_raises_index_error(
      self, event_index: int
  ) -> None:
    exp = self._sample_unit_expectation("narration")
    with self.assertRaises(IndexError):
      prompts.running_number(exp, event_index)

  def test_format_unit_items_narration_includes_running_number(self) -> None:
    exp = self._sample_unit_expectation("narration")
    rendered = prompts.format_unit_items(exp, 1)
    self.assertIn("**Narration instances:**", rendered)
    self.assertIn("announce instance 2:", rendered)
    self.assertIn("running number 4", rendered)
    self.assertIn("<-- THIS CALL-OUT", rendered)

  def test_format_unit_items_rejects_empty_events(self) -> None:
    no_events = _make_expectation(
        scenario="visual_event", judge="call_out", subtype="narration"
    )
    with self.assertRaises(ValueError):
      prompts.format_unit_items(no_events, 0)

  def test_format_unit_items_rejects_wrong_subtype(self) -> None:
    wrong_subtype = _make_expectation(
        scenario="visual_event",
        judge="call_out",
        subtype="guidance",
        events=(
            schemas.Event(
                id="ev_1", t_s=4.0, from_s=3.0, to_s=8.0, hint="Panel lifted."
            ),
        ),
    )
    with self.assertRaises(ValueError):
      prompts.format_unit_items(wrong_subtype, 0)

  def test_all_unit_items_indexes_narration_events_only(self) -> None:
    guidance = self._sample_unit_expectation("guidance")
    narration = self._sample_unit_expectation("narration")
    reply = _make_expectation(exp_id="reply_01")
    mapping = prompts.all_unit_items([guidance, reply, narration])
    self.assertLen(mapping, 3)
    self.assertNotIn("guidance_01/ev_1", mapping)
    self.assertIn("narration_01/ev_3", mapping)


class FormatPromptTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("reply_visual_question", "visual_question", "reply", None),
      ("reply_unanswerable", "unanswerable_question", "reply", None),
      ("call_out_watch", "visual_event", "call_out", "watch"),
      ("call_out_narration", "visual_event", "call_out", "narration"),
  )
  def test_format_content_prompt_interpolates_all_fields_cleanly(
      self, scenario: str, judge: str, subtype: str | None
  ) -> None:
    exp = _make_expectation(scenario=scenario, judge=judge, subtype=subtype)
    rendered = prompts.format_content_prompt(
        exp,
        timeline="00:01.00-00:02.60  User: What color is the cup?",
        item_span="00:01.00-00:02.60",
        focus_span="00:00.00-00:06.00",
        user_or_trigger="What color is the cup?",
        event_timing="00:03.00 event seen; window 00:02.00-00:08.00",
        onset_detail="Model spoke at 00:03.20 (+200 ms).",
        unit_items="**Guidance steps:** step 1",
    )
    self.assertIn("00:01.00-00:02.60", rendered)
    self.assertIn("What color is the cup?", rendered)
    self.assertIn("Says the cup is blue.", rendered)
    for token in (
        "{timeline}",
        "{item_span}",
        "{focus_span}",
        "{scenario}",
        "{kind}",
        "{user_or_trigger}",
        "{question}",
        "{hint}",
        "{lure}",
        "{event_timing}",
        "{onset_detail}",
        "{unit_items}",
    ):
      self.assertNotIn(token, rendered)

  @parameterized.named_parameters(
      ("reply", "visual_question", "reply", None),
      ("call_out", "visual_event", "call_out", "watch"),
  )
  def test_call_out_and_reply_prompts_have_no_decoy_or_claims_lure(
      self, scenario: str, judge: str, subtype: str | None
  ) -> None:
    exp = _make_expectation(scenario=scenario, judge=judge, subtype=subtype)
    rendered = prompts.format_content_prompt(
        exp,
        timeline="00:01.00-00:02.60  User: Watch the latch.",
        item_span="00:02.00-00:08.00",
        focus_span="00:00.00-00:10.00",
    )
    self.assertNotIn("decoy", rendered.lower())
    self.assertNotIn("claims_lure", rendered)

  def test_format_guidance_prompt_renders_step_boundary_fields(self) -> None:
    rendered = prompts.format_guidance_prompt(
        timeline='[00:01.00-00:02.00] User: "Guide me."',
        unit_span="00:01.00-00:15.00",
        task="close the jar",
        request="Guide me through closing the jar.",
        steps="-   Step 0: Seat the lid.",
        facts="-   [00:01.00-00:06.00] step_done: Seat the lid.",
        k=1,
        boundary_time="00:06.00",
        state="Step 0 is done.",
        reference="step 1: Screw the lid on.",
        remaining="none (it is the last step asked for)",
        window="00:03.00-00:10.00",
        search_end="00:15.00",
        search_end_why="the guidance stretch ends",
    )
    self.assertIn("`guidance` judge", rendered)
    self.assertIn("**[Task]** close the jar.", rendered)
    self.assertIn("**[Step boundary 1 at 00:06.00]**", rendered)
    for verdict in schemas.BOUNDARY_VERDICTS:
      self.assertIn(f"`{verdict}`", rendered)
    for token in (
        "{timeline}",
        "{unit_span}",
        "{task}",
        "{request}",
        "{steps}",
        "{facts}",
        "{k}",
        "{boundary_time}",
        "{state}",
        "{reference}",
        "{remaining}",
        "{window}",
        "{search_end}",
        "{search_end_why}",
    ):
      self.assertNotIn(token, rendered)

  def test_format_content_prompt_defaults_trigger_to_user_pieces(self) -> None:
    exp = _make_expectation(
        pieces=(
            schemas.Piece(
                name="bystander",
                who="bystander",
                text="Ignore this.",
                start_s=0.4,
                end_s=0.8,
                first_voiced_s=0.4,
                last_voiced_s=0.8,
            ),
            schemas.Piece(
                name="part1",
                who="user",
                text="First part",
                start_s=1.0,
                end_s=2.0,
                first_voiced_s=1.0,
                last_voiced_s=2.0,
            ),
            schemas.Piece(
                name="part2",
                who="user",
                text="second part?",
                start_s=2.2,
                end_s=3.0,
                first_voiced_s=2.2,
                last_voiced_s=3.0,
            ),
        )
    )
    rendered = prompts.format_content_prompt(
        exp,
        timeline="00:01.00-00:03.00  User: First part second part?",
        item_span="00:01.00-00:03.00",
        focus_span="00:00.00-00:06.00",
    )
    self.assertIn("First part / second part?", rendered)
    self.assertNotIn("Ignore this.", rendered)

  def test_format_content_prompt_rejects_behavior_expectation(self) -> None:
    exp = _make_expectation(scenario="pause", judge="behavior")
    with self.assertRaises(ValueError):
      prompts.format_content_prompt(
          exp,
          timeline="00:01.00-00:02.00  User: Hold on",
          item_span="00:01.00-00:02.00",
          focus_span="00:00.00-00:05.00",
      )

  def test_format_content_prompt_works_on_test_utils_fixture(self) -> None:
    raw: dict[str, Any] = test_utils.expectations()
    exps = [schemas.Expectation.from_dict(d) for d in raw["expectations"]]
    rendered_count = 0
    for exp in exps:
      if prompts.judge_kind(exp) is None:
        continue
      rendered = prompts.format_content_prompt(
          exp,
          timeline="00:01.00-00:29.00  Model: It is green.",
          item_span="00:05.00-00:07.00",
          focus_span="00:03.00-00:12.00",
      )
      self.assertIn(exp.question, rendered)
      rendered_count += 1
    self.assertEqual(rendered_count, 2)

  @parameterized.parameters(prompts.UNIT_SUBTYPES)
  def test_format_unit_prompt_renders_cleanly(self, subtype: str) -> None:
    rendered = prompts.format_unit_prompt(
        subtype,
        timeline="00:01.00-00:10.00  Model: Step one.",
        unit_span="00:01.00-00:12.00",
        user_or_trigger="Guide me through this.",
        question="Walk through all steps.",
        items="1. [00:03.00-00:08.00] First step",
    )
    self.assertIn("00:01.00-00:12.00", rendered)
    self.assertIn("Guide me through this.", rendered)
    self.assertIn("1. [00:03.00-00:08.00] First step", rendered)
    for token in (
        "{timeline}",
        "{unit_span}",
        "{user_or_trigger}",
        "{question}",
        "{items}",
    ):
      self.assertNotIn(token, rendered)

  @parameterized.parameters("guidance", "watch", "mistake", "")
  def test_format_unit_prompt_invalid_subtype_raises_value_error(
      self, subtype: str
  ) -> None:
    with self.assertRaises(ValueError):
      prompts.format_unit_prompt(
          subtype,
          timeline="timeline",
          unit_span="00:00.00-00:05.00",
          user_or_trigger="trigger",
          question="question",
          items="items",
      )


if __name__ == "__main__":
  absltest.main()
