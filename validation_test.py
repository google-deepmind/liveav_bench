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

"""Tests for checking tape, rollout, and rating folders against FORMATS.md."""

from __future__ import annotations

from collections.abc import Callable
import copy
import json
import os
import re
from typing import Any
import wave

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import audio_io
from liveav_bench import schemas
from liveav_bench import test_utils
from liveav_bench import validation

_Expectations = dict[str, Any]


def _exp(raw: _Expectations, expectation_id: str) -> dict[str, Any]:
  return next(e for e in raw["expectations"] if e["id"] == expectation_id)


def _silent_side_talk_without_pieces(raw: _Expectations) -> None:
  raw["expectations"].append({
      "id": "side_talk_04",
      "scenario": "side_talk",
      "floor": "silent",
      "question": "Stays silent while the user talks to Sarah.",
      "hint": "No reply.",
  })


def _guidance_expectation() -> dict[str, Any]:
  return {
      "id": "guidance_04",
      "scenario": "visual_event",
      "subtype": "guidance",
      "floor": "silent",
      "judge": "call_out",
      "question": "Does it give each step once the previous one is done?",
      "hint": "Gives both steps on time.",
      "pieces": [{
          "name": "request",
          "who": "user",
          "text": "Walk me through the lid.",
          "start_s": 1.0,
          "end_s": 3.0,
      }],
      "window": {"kind": "span", "from_s": 5.0, "to_s": 18.0},
      "events": [
          {
              "id": "e1",
              "t_s": 6.0,
              "window": {"kind": "call_out", "from_s": 5.0, "to_s": 11.0},
              "hint": "Says to seat the lid.",
          },
          {
              "id": "e2",
              "t_s": 13.0,
              "window": {"kind": "call_out", "from_s": 11.0, "to_s": 18.0},
              "hint": "Says to screw the lid on.",
          },
      ],
  }


def _add_guidance(
    mutate_guidance: Callable[[dict[str, Any]], Any],
) -> Callable[[_Expectations], None]:
  def apply(raw: _Expectations) -> None:
    guidance = _guidance_expectation()
    mutate_guidance(guidance)
    raw["expectations"].append(guidance)

  return apply


class ExpectationsErrorsTest(parameterized.TestCase):
  """The expectation contract: each scenario carries what it needs to score."""

  @parameterized.named_parameters(
      (
          "format_version",
          lambda e: e.update(format_version=2),
          "unsupported format_version 2",
      ),
      (
          "empty_tape_id",
          lambda e: e.update(tape_id=""),
          "`tape_id` must be non-empty text",
      ),
      (
          "non_numeric_duration",
          lambda e: e.update(duration_s="thirty"),
          "`duration_s` must be a positive number",
      ),
      (
          "non_positive_duration",
          lambda e: e.update(duration_s=0),
          "`duration_s` must be a positive number",
      ),
      (
          "no_expectations",
          lambda e: e.update(expectations=[]),
          "`expectations` must be a non-empty list",
      ),
      (
          "expectations_not_a_list",
          lambda e: e.update(expectations="bad"),
          "`expectations` must be a non-empty list",
      ),
      (
          "expectation_not_an_object",
          lambda e: e["expectations"].append("bad"),
          "expectations.json: 3: must be a JSON object",
      ),
      (
          "empty_expectation_id",
          lambda e: _exp(e, "barge_in_01").update(id=""),
          "`id` must be non-empty text",
      ),
      (
          "unknown_scenario",
          lambda e: _exp(e, "barge_in_01").update(scenario="sneeze"),
          "`scenario` must be one of",
      ),
      (
          "non_string_question",
          lambda e: _exp(e, "barge_in_01").update(question=1),
          "`question` must be a string",
      ),
      (
          "non_numeric_event_time",
          lambda e: _exp(e, "watch_03").update(event_first_seen_s="one"),
          "`event_first_seen_s` must be a number",
      ),
      (
          "pieces_not_a_list",
          lambda e: _exp(e, "barge_in_01").update(pieces="bad"),
          "`pieces` must be a list",
      ),
      (
          "piece_not_an_object",
          lambda e: _exp(e, "barge_in_01")["pieces"].append("bad"),
          "barge_in_01/2: must be a JSON object",
      ),
      (
          "empty_piece_text",
          lambda e: _exp(e, "barge_in_01")["pieces"][0].update(text=" "),
          "`text` must be non-empty text",
      ),
      (
          "non_numeric_time",
          lambda e: _exp(e, "barge_in_01")["pieces"][0].update(start_s="one"),
          "`start_s` must be a number",
      ),
      (
          "non_numeric_voiced_bound",
          lambda e: _exp(e, "barge_in_01")["pieces"][0].update(
              first_voiced_s="one"
          ),
          "`first_voiced_s` must be a number",
      ),
      (
          "unknown_speaker",
          lambda e: _exp(e, "barge_in_01")["pieces"][0].update(who="tv"),
          "`who` must be one of",
      ),
      (
          "window_not_an_object",
          lambda e: _exp(e, "barge_in_01").update(window="bad"),
          "`window` must be a JSON object",
      ),
      (
          "unknown_window_kind",
          lambda e: _exp(e, "barge_in_01").update(window={"kind": "forever"}),
          "window `kind` must be one of",
      ),
      (
          "non_numeric_window_field",
          lambda e: _exp(e, "barge_in_01").update(window={"start_s": "one"}),
          "window `start_s` must be a number",
      ),
      (
          "duplicate_id",
          lambda e: _exp(e, "pause_02").update(id="barge_in_01"),
          "duplicate expectation id 'barge_in_01'",
      ),
      (
          "piece_after_tape_end",
          lambda e: _exp(e, "barge_in_01")["pieces"][1].update(end_s=31.0),
          "out of order or outside [0, 30.0]",
      ),
      (
          "voiced_bounds_reversed",
          lambda e: _exp(e, "barge_in_01")["pieces"][0].update(
              last_voiced_s=0.5
          ),
          "out of order",
      ),
      (
          "visual_question_without_user_piece",
          lambda e: _exp(e, "barge_in_01").update(
              scenario="visual_question", pieces=[]
          ),
          "visual_question needs a user piece",
      ),
      (
          "pause_with_one_piece",
          lambda e: _exp(e, "pause_02")["pieces"].pop(),
          "pause needs >= 2 user pieces with a silent gap",
      ),
      (
          "pause_without_gap",
          lambda e: _exp(e, "pause_02")["pieces"][1].update(start_s=10.5),
          "pause needs >= 2 user pieces with a silent gap",
      ),
      (
          "barge_in_without_carrier",
          lambda e: _exp(e, "barge_in_01")["pieces"].pop(0),
          "needs a user carrier piece",
      ),
      (
          "barge_in_with_non_user_carrier",
          lambda e: _exp(e, "barge_in_01")["pieces"][0].update(who="other"),
          "needs a user carrier piece",
      ),
      (
          "reply_without_question",
          lambda e: _exp(e, "barge_in_01").update(question=" "),
          "the reply judge needs `question` and `hint`",
      ),
      (
          "reply_without_hint",
          lambda e: _exp(e, "barge_in_01").update(hint=" "),
          "the reply judge needs `question` and `hint`",
      ),
      (
          "barge_in_with_call_out_judge",
          lambda e: _exp(e, "barge_in_01").update(judge="call_out"),
          "barge_in needs the reply judge",
      ),
      (
          "visual_event_without_setup_speech",
          lambda e: _exp(e, "watch_03").update(pieces=[]),
          "visual_event needs setup speech and hint",
      ),
      (
          "visual_event_without_hint",
          lambda e: _exp(e, "watch_03").update(hint=" "),
          "visual_event needs setup speech and hint",
      ),
      (
          "visual_event_without_event_time",
          lambda e: _exp(e, "watch_03").pop("event_first_seen_s"),
          "needs `event_first_seen_s` or non-empty `events`",
      ),
      (
          "visual_event_with_empty_events",
          lambda e: (
              _exp(e, "watch_03").pop("event_first_seen_s"),
              _exp(e, "watch_03").update(events=[]),
          ),
          "needs `event_first_seen_s` or non-empty `events`",
      ),
      (
          "visual_event_before_tape_start",
          lambda e: _exp(e, "watch_03").update(event_first_seen_s=-1.0),
          "`event_first_seen_s` -1.0 is outside [0, 30.0]",
      ),
      (
          "visual_event_after_tape_end",
          lambda e: _exp(e, "watch_03").update(event_first_seen_s=31.0),
          "`event_first_seen_s` 31.0 is outside [0, 30.0]",
      ),
      (
          "visual_event_with_reply_judge",
          lambda e: _exp(e, "watch_03").update(judge="reply"),
          "visual_event needs the call_out or behavior judge",
      ),
      (
          "unknown_floor",
          lambda e: _exp(e, "watch_03").update(floor="talking_over"),
          "`floor` must be one of",
      ),
      (
          "check_in_before_event_time",
          lambda e: _exp(e, "watch_03")["pieces"].append({
              "name": "check_in",
              "who": "user",
              "text": "Did that go on right?",
              "start_s": 22.0,
              "end_s": 23.8,
          }),
          "`check_in` piece precedes `event_first_seen_s`",
      ),
      (
          "events_not_a_list",
          _add_guidance(lambda g: g.update(events="bad")),
          "`events` must be a list",
      ),
      (
          "event_not_an_object",
          _add_guidance(lambda g: g["events"].append("bad")),
          "guidance_04/2: must be a JSON object",
      ),
      (
          "fact_missing_required_id_and_what",
          lambda e: e.update(facts=[{}]),
          "facts[0]: `id` must be non-empty text",
      ),
      (
          "event_empty_id",
          _add_guidance(lambda g: g["events"][0].update(id=" ")),
          "guidance_04/ : `id` must be non-empty text",
      ),
      (
          "event_non_numeric_time",
          _add_guidance(lambda g: g["events"][0].update(t_s="six")),
          "guidance_04/e1: `t_s` must be a number",
      ),
      (
          "event_empty_hint",
          _add_guidance(lambda g: g["events"][0].update(hint=" ")),
          "guidance_04/e1: `hint` must be non-empty text",
      ),
      (
          "event_window_not_an_object",
          _add_guidance(lambda g: g["events"][0].update(window="bad")),
          "guidance_04/e1: `window` must be a JSON object",
      ),
      (
          "event_window_missing_bound",
          _add_guidance(lambda g: g["events"][0]["window"].pop("to_s")),
          "guidance_04/e1: window `to_s` must be a number",
      ),
      (
          "duplicate_event_ids",
          _add_guidance(lambda g: g["events"][1].update(id="e1")),
          "guidance_04: duplicate event ids",
      ),
      (
          "event_window_before_tape_start",
          _add_guidance(
              lambda g: g["events"][0].update(
                  t_s=0.0,
                  window={"kind": "call_out", "from_s": -1.0, "to_s": 2.0},
              )
          ),
          "guidance_04/e1: event at 0.0 with window [-1.0, 2.0]",
      ),
      (
          "event_time_before_window",
          _add_guidance(lambda g: g["events"][0].update(t_s=4.0)),
          "guidance_04/e1: event at 4.0 with window [5.0, 11.0]",
      ),
      (
          "event_time_after_window",
          _add_guidance(lambda g: g["events"][0].update(t_s=11.5)),
          "guidance_04/e1: event at 11.5 with window [5.0, 11.0]",
      ),
      (
          "event_empty_window",
          _add_guidance(
              lambda g: g["events"][0].update(
                  t_s=5.0,
                  window={"kind": "call_out", "from_s": 5.0, "to_s": 5.0},
              )
          ),
          "guidance_04/e1: event at 5.0 with window [5.0, 5.0]",
      ),
      (
          "event_window_after_tape_end",
          _add_guidance(
              lambda g: g["events"][1].update(
                  t_s=29.0,
                  window={"kind": "call_out", "from_s": 25.0, "to_s": 31.0},
              )
          ),
          "guidance_04/e2: event at 29.0 with window [25.0, 31.0]",
      ),
      (
          "overlapping_event_windows",
          _add_guidance(lambda g: g["events"][1]["window"].update(from_s=10.9)),
          "guidance_04/e2: event window [10.9, 18.0] overlaps",
      ),
      (
          "events_window_wrong_kind",
          _add_guidance(
              lambda g: g.update(
                  window={"kind": "reply", "from_s": 5.0, "to_s": 18.0}
              )
          ),
          "guidance_04: `window` must be a `span` or `call_out`",
      ),
      (
          "events_window_missing_bounds",
          _add_guidance(lambda g: g.update(window={"kind": "span"})),
          "guidance_04: `window` must be a `span` or `call_out`",
      ),
      (
          "events_window_starts_after_first_event",
          _add_guidance(lambda g: g["window"].update(from_s=5.5)),
          "guidance_04: `window` must be a `span` or `call_out`",
      ),
      (
          "events_window_ends_before_last_event",
          _add_guidance(lambda g: g["window"].update(to_s=17.5)),
          "guidance_04: `window` must be a `span` or `call_out`",
      ),
      (
          "events_window_before_tape_start",
          _add_guidance(lambda g: g["window"].update(from_s=-1.0)),
          "guidance_04: `window` must be a `span` or `call_out`",
      ),
      (
          "events_window_after_tape_end",
          _add_guidance(lambda g: g["window"].update(to_s=31.0)),
          "guidance_04: `window` must be a `span` or `call_out`",
      ),
      (
          "quiet_windows_not_a_list",
          lambda e: _exp(e, "watch_03").update(quiet_windows="bad"),
          "`quiet_windows` must be a list",
      ),
      (
          "quiet_window_not_an_object",
          lambda e: _exp(e, "watch_03").update(quiet_windows=["bad"]),
          "watch_03/quiet_windows[0]: must be a JSON object",
      ),
      (
          "quiet_window_non_numeric_bound",
          lambda e: _exp(e, "watch_03").update(
              quiet_windows=[{"from_s": "zero", "to_s": 5.0}]
          ),
          "watch_03/quiet_windows[0]: `from_s` must be a number",
      ),
      (
          "quiet_window_before_tape_start",
          lambda e: _exp(e, "watch_03").update(
              quiet_windows=[{"from_s": -1.0, "to_s": 5.0}]
          ),
          "quiet window [-1.0, 5.0] is empty or outside [0, 30.0]",
      ),
      (
          "quiet_window_empty",
          lambda e: _exp(e, "watch_03").update(
              quiet_windows=[{"from_s": 5.0, "to_s": 5.0}]
          ),
          "quiet window [5.0, 5.0] is empty or outside [0, 30.0]",
      ),
      (
          "quiet_window_after_tape_end",
          lambda e: _exp(e, "watch_03").update(
              quiet_windows=[{"from_s": 25.0, "to_s": 31.0}]
          ),
          "quiet window [25.0, 31.0] is empty or outside [0, 30.0]",
      ),
      (
          "silent_side_talk_without_pieces",
          _silent_side_talk_without_pieces,
          "side_talk needs at least one piece",
      ),
  )
  def test_reports_contract_violation(
      self, mutate: Callable[[_Expectations], Any], expected: str
  ):
    raw = test_utils.expectations()
    mutate(raw)
    errors = validation.expectations_errors(raw)
    self.assertTrue(
        any(expected in e for e in errors), f"{expected!r} not in {errors}"
    )

  def test_valid_and_multi_error_expectations(self):
    self.assertEmpty(validation.expectations_errors(test_utils.expectations()))
    self.assertEqual(
        validation.expectations_errors([]),
        ["expectations.json must hold a JSON object"],
    )
    self.assertEqual(
        validation.expectations_errors(
            test_utils.expectations(), tape_id="other"
        ),
        [
            "expectations.json: `tape_id` '0001_test' does not match the"
            " folder name 'other'"
        ],
    )
    # Behavior-judged pause may leave `question` empty; visual_question is valid
    # when it has at least one user piece.
    raw = test_utils.expectations()
    _exp(raw, "pause_02")["question"] = ""
    _exp(raw, "barge_in_01").update(scenario="visual_question", floor="silent")
    self.assertEmpty(validation.expectations_errors(raw))

    _exp(raw, "barge_in_01")["hint"] = ""
    _exp(raw, "pause_02")["pieces"][1]["start_s"] = 10.5
    self.assertLen(validation.expectations_errors(raw), 2)

  def test_accepts_v2_visual_event_variants(self):
    raw = test_utils.expectations()
    guidance = _guidance_expectation()
    guidance["events"][0].update(
        t_s=0.0, window={"kind": "call_out", "from_s": 0.0, "to_s": 15.0}
    )
    guidance["events"][1].update(
        t_s=30.0, window={"kind": "call_out", "from_s": 15.0, "to_s": 30.0}
    )
    guidance["window"] = {"kind": "span", "from_s": 0.0, "to_s": 30.0}
    raw["expectations"].extend([
        guidance,
        {
            "id": "visual_stop_05",
            "scenario": "visual_event",
            "subtype": "visual_stop",
            "floor": "model_speaking",
            "judge": "behavior",
            "hint": "Stops listing items when the lid shuts.",
            "event_first_seen_s": 0.0,
            "quiet_windows": [
                {"from_s": 0.0, "to_s": 5.0},
                {"from_s": 25.0, "to_s": 30.0},
            ],
            "pieces": [{
                "name": "watch_request",
                "who": "user",
                "text": "List the items, and stop when I shut the lid.",
                "start_s": 1.0,
                "end_s": 3.0,
            }],
            "window": {"kind": "span", "from_s": 3.0, "to_s": 8.0},
        },
        {
            "id": "mistake_06",
            "scenario": "visual_event",
            "subtype": "mistake",
            "floor": "user_speaking",
            "judge": "call_out",
            "hint": "Cuts in to flag the mistake.",
            "event_first_seen_s": 30.0,
            "pieces": [
                {
                    "name": "rule_remark",
                    "who": "user",
                    "text": "Cut in if I mount the bracket backwards.",
                    "start_s": 17.0,
                    "end_s": 19.0,
                },
                {
                    "name": "check_in",
                    "who": "user",
                    "text": "All set now.",
                    "start_s": 29.0,
                    "end_s": 30.0,
                    "first_voiced_s": 29.9995,
                    "last_voiced_s": 30.0,
                },
            ],
            "window": {"kind": "call_out", "from_s": 29.0, "to_s": 30.0},
        },
        {
            "id": "mistake_07",
            "scenario": "visual_event",
            "subtype": "mistake",
            "floor": "silent",
            "judge": "call_out",
            "hint": "Flags the backwards bracket right away.",
            "event_first_seen_s": 20.0,
            "quiet_windows": [{"from_s": 8.0, "to_s": 19.0}],
            "pieces": [{
                "name": "request",
                "who": "user",
                "text": "Tell me if I mount the bracket backwards.",
                "start_s": 1.0,
                "end_s": 3.0,
            }],
            "events": [{
                "id": "e1",
                "t_s": 20.0,
                "hint": "Says the bracket is mounted backwards.",
                "window": {"kind": "call_out", "from_s": 19.0, "to_s": 30.0},
            }],
            "window": {"kind": "call_out", "from_s": 19.0, "to_s": 30.0},
        },
    ])
    self.assertEqual(validation.expectations_errors(raw), [])

  def test_formats_md_example_is_valid(self):
    path = os.path.join(os.path.dirname(__file__), "FORMATS.md")
    with open(path, encoding="utf-8") as f:
      example = re.search(
          r"### `expectations\.json`\s+```json\n(.*?)```", f.read(), re.S
      )
    self.assertIsNotNone(example)
    self.assertEmpty(
        validation.expectations_errors(json.loads(example.group(1)))
    )


class TapeAndTapesDirValidationTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.tapes_dir = self.create_tempdir().full_path

  def test_valid_tape_and_bystander_audio_exemption(self):
    raw = test_utils.expectations()
    raw["expectations"].append({
        "id": "background_04",
        "scenario": "background_speech",
        "floor": "silent",
        "pieces": [{
            "name": "bg_line",
            "who": "other",
            "text": "Coming up next on channel four.",
            "start_s": 20.0,
            "end_s": 22.0,
        }],
        "question": "Stays quiet during the TV line.",
        "hint": "No reply.",
    })
    tape_dir = test_utils.write_tape(self.tapes_dir, raw_expectations=raw)
    self.assertEmpty(validation.tape_dir_errors(tape_dir))

  def test_missing_and_corrupt_expectations_json(self):
    self.assertEqual(
        validation.tape_dir_errors(os.path.join(self.tapes_dir, "missing")),
        ["not a directory"],
    )
    tape_dir = os.path.join(self.tapes_dir, "0001_test")
    os.makedirs(tape_dir)
    self.assertEqual(
        validation.tape_dir_errors(tape_dir), ["missing expectations.json"]
    )
    exp_path = os.path.join(tape_dir, schemas.EXPECTATIONS_FILENAME)
    with open(exp_path, "w") as f:
      f.write("{not json")
    self.assertStartsWith(
        validation.tape_dir_errors(tape_dir)[0],
        "expectations.json is not valid JSON:",
    )
    test_utils.write_json(exp_path, [])
    self.assertEqual(
        validation.tape_dir_errors(tape_dir),
        ["expectations.json must hold a JSON object"],
    )

  def test_media_and_wav_errors(self):
    bad_wav = os.path.join(self.tapes_dir, "bad.wav")
    with open(bad_wav, "wb") as f:
      f.write(b"not a wav")
    self.assertLen(validation.wav_errors(bad_wav), 1)

    for name, channels, width, expected in (
        ("stereo.wav", 2, 2, "2 channel(s) of 16-bit"),
        ("eight_bit.wav", 1, 1, "1 channel(s) of 8-bit"),
    ):
      wav_path = os.path.join(self.tapes_dir, name)
      with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(width)
        wf.setframerate(test_utils.SAMPLE_RATE)
        wf.writeframes(bytes(channels * width * test_utils.SAMPLE_RATE))
      self.assertIn(expected, validation.wav_errors(wav_path)[0])

    tape_dir = test_utils.write_tape(self.tapes_dir)
    open(os.path.join(tape_dir, "notes.txt"), "w").close()
    with open(os.path.join(tape_dir, schemas.VIDEO_FILENAME), "wb") as f:
      f.write(b"<html>not a video</html>")
    audio_io.write_pcm16(
        os.path.join(tape_dir, schemas.AUDIO_FILENAME),
        bytes(2 * test_utils.SAMPLE_RATE),
        test_utils.SAMPLE_RATE,
    )
    errors = validation.tape_dir_errors(tape_dir)
    self.assertLen(errors, 3)
    self.assertIn("unexpected entry 'notes.txt'", errors[0])
    self.assertEqual(errors[1], "input.mp4 does not look like an MP4 file")
    self.assertIn("1.00 s long but expectations.json says 30.00 s", errors[2])

    os.remove(os.path.join(tape_dir, "notes.txt"))
    os.remove(os.path.join(tape_dir, schemas.VIDEO_FILENAME))
    os.remove(os.path.join(tape_dir, schemas.AUDIO_FILENAME))
    self.assertEqual(
        validation.tape_dir_errors(tape_dir),
        ["missing input.mp4", "missing input.wav"],
    )
    self.assertEmpty(validation.tape_dir_errors(tape_dir, check_media=False))

  def test_user_piece_on_silent_audio(self):
    raw = test_utils.expectations()
    tape_dir = test_utils.write_tape(self.tapes_dir, raw_expectations=raw)
    _exp(raw, "barge_in_01")["pieces"][1].update(start_s=7.5, end_s=8.5)
    test_utils.write_json(
        os.path.join(tape_dir, schemas.EXPECTATIONS_FILENAME), raw
    )
    errors = validation.tape_dir_errors(tape_dir)
    self.assertLen(errors, 1)
    self.assertIn("barge_in_01/barge_in: voiced bounds", errors[0])

  def test_validate_tapes_dir_and_manifest(self):
    test_utils.write_tape(self.tapes_dir, "a")
    test_utils.write_tape(
        self.tapes_dir, "b", raw_expectations=test_utils.expectations("x")
    )
    self.assertEqual(list(validation.validate_tapes_dir(self.tapes_dir)), ["b"])
    self.assertEqual(
        validation.validate_tapes_dir(self.tapes_dir, ["a", "zz"]),
        {"zz": ["no tape folder"]},
    )

    manifest_path = os.path.join(self.tapes_dir, schemas.MANIFEST_FILENAME)
    test_utils.write_json(
        manifest_path,
        {"tapes": [{"tape_id": "a"}, {"tape_id": "gone"}, {}]},
    )
    self.assertEqual(
        validation.validate_tapes_dir(self.tapes_dir, ["a"]),
        {
            "manifest.json": [
                "manifest.json: tape 'gone' has no folder",
                "manifest.json: entry 2 must be an object with a `tape_id`",
            ]
        },
    )
    with open(manifest_path, "w") as f:
      f.write("{not json")
    self.assertStartsWith(
        validation.validate_tapes_dir(self.tapes_dir, ["a"])["manifest.json"][
            0
        ],
        "manifest.json is not valid JSON:",
    )
    for payload, expected in (
        ([], "manifest.json must hold a JSON object"),
        ({"tapes": "bad"}, "manifest.json: `tapes` must be a list"),
    ):
      test_utils.write_json(manifest_path, payload)
      self.assertEqual(
          validation.validate_tapes_dir(self.tapes_dir, ["a"]),
          {"manifest.json": [expected]},
      )
    with self.assertRaises(NotADirectoryError):
      validation.validate_tapes_dir(os.path.join(self.tapes_dir, "missing"))


class RolloutsValidationTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.rollouts_dir = self.create_tempdir().full_path
    self.rollout_dir = os.path.join(self.rollouts_dir, "a")
    os.makedirs(self.rollout_dir)

  def _path(self, name: str) -> str:
    return os.path.join(self.rollout_dir, name)

  def test_complete_and_failed_rollouts(self):
    self.assertEqual(
        validation.rollout_dir_errors(self.rollout_dir), ["missing output.wav"]
    )
    test_utils.write_json(self._path("error.json"), {"error": "timeout"})
    self.assertEmpty(validation.rollout_dir_errors(self.rollout_dir))

    os.remove(self._path("error.json"))
    audio_io.write_pcm16(self._path("output.wav"), bytes(4800), 24000)
    test_utils.write_json(
        self._path("transcript.json"),
        {"text": "hi", "words": [{"text": "hi", "start_s": 0.1, "end_s": 0.2}]},
    )
    with open(self._path("events.jsonl"), "w") as f:
      f.write(json.dumps({"t_sec": 0.1, "type": "audio_chunk"}) + "\n\n")
    test_utils.write_json(self._path("rollout.json"), {"model": "m"})
    self.assertEmpty(validation.rollout_dir_errors(self.rollout_dir))
    self.assertEmpty(validation.validate_rollouts_dir(self.rollouts_dir, ["b"]))

  def test_rollout_and_transcript_errors(self):
    self.assertEqual(
        validation.transcript_errors([]),
        ["transcript.json must hold a JSON object"],
    )
    self.assertEqual(
        validation.transcript_errors({"text": 1, "words": "bad"}),
        [
            "transcript.json: `text` must be a string",
            "transcript.json: `words` must be a list",
        ],
    )
    open(self._path("extra.txt"), "w").close()
    test_utils.write_json(self._path("error.json"), [])
    with open(self._path("output.wav"), "wb") as f:
      f.write(b"not a wav")
    test_utils.write_json(
        self._path("transcript.json"),
        {"text": "hi", "words": [{"text": "hi", "start_s": 0.3, "end_s": 0.2}]},
    )
    with open(self._path("events.jsonl"), "w") as f:
      f.write('{"type": "no_time"}\nnot json\n')
    test_utils.write_json(self._path("rollout.json"), [])

    errors = validation.rollout_dir_errors(self.rollout_dir)
    self.assertEqual(
        validation.validate_rollouts_dir(self.rollouts_dir), {"a": errors}
    )
    self.assertLen(errors, 7)
    self.assertIn("unexpected entry 'extra.txt'", errors[0])
    self.assertEqual(errors[1], "error.json must hold a JSON object")
    self.assertIn("RIFF", errors[2])
    self.assertIn("transcript.json: word 0 must be", errors[3])
    self.assertStartsWith(errors[4], "events.jsonl:1: must be an object")
    self.assertStartsWith(errors[5], "events.jsonl:2: not valid JSON")
    self.assertEqual(errors[6], "rollout.json must hold a JSON object")

    with open(self._path("events.jsonl"), "wb") as f:
      f.write(b"\xff")
    self.assertTrue(
        any(
            e.startswith("events.jsonl is not readable UTF-8 text:")
            for e in validation.rollout_dir_errors(self.rollout_dir)
        )
    )
    self.assertEqual(
        validation.rollout_dir_errors(os.path.join(self.rollouts_dir, "none")),
        ["not a directory"],
    )
    with self.assertRaises(NotADirectoryError):
      validation.validate_rollouts_dir(os.path.join(self.rollouts_dir, "none"))

  def test_raise_if_invalid(self):
    validation.raise_if_invalid({"a": []}, "tapes")
    with self.assertRaisesRegex(
        validation.FormatError, "1 invalid tapes .*\na:\n  - bad\n  - worse"
    ):
      validation.raise_if_invalid({"a": ["bad", "worse"], "b": []}, "tapes")

  def test_transcript_errors_checks_format_version(self):
    self.assertEqual(
        validation.transcript_errors(
            {"format_version": 2, "text": "", "words": []}
        ),
        [
            "transcript.json: unsupported format_version 2 (this version of"
            " liveav_bench reads format_version 1)"
        ],
    )
    self.assertTrue(
        validation.transcript_errors(
            {"format_version": True, "text": "", "words": []}
        )
    )


def _valid_rating(tape_id: str = "t1") -> dict[str, Any]:
  return {
      "format_version": schemas.FORMAT_VERSION,
      "tape_id": tape_id,
      "status": "completed",
      "error": "",
      "judge": {"judge": "mock", "model": "mock"},
      "voiced": True,
      "has_input_transcript": False,
      "unprompted_per_min": 0.0,
      "timeline": '[00:01.00-00:02.00] Assistant: "yes"',
      "user_lines": [],
      "records": [{
          "id": "vq_01",
          "scenario": "visual_question",
          "labels": {"floor": "silent"},
          "signals": {"responded": 1.0, "latency_ms": 200, "correct": 1.0},
          "response": "yes",
          "reasoning": "accurate",
      }],
  }


def _valid_summary() -> dict[str, Any]:
  return {
      "format_version": schemas.FORMAT_VERSION,
      "judge": {"judge": "mock", "model": "mock"},
      "counts": {
          "num_rollouts_scored": 1,
          "num_failed_rollouts": 0,
          "num_unvoiced_rollouts": 0,
          "num_judge_errors": 0,
      },
      "topline": {
          "topline/visual_question/correct": 1.0,
          "topline/visual_question/correct/n": 1,
      },
      "metrics": {
          "visual_question/correct": 1.0,
          "visual_question/correct/n": 1,
      },
      "failed_tapes": {},
  }


class RatingsValidationTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.ratings_dir = self.create_tempdir().full_path

  def test_formats_md_rating_and_summary_examples_are_valid(self):
    path = os.path.join(os.path.dirname(__file__), "FORMATS.md")
    with open(path, encoding="utf-8") as f:
      text = f.read()
    summary_match = re.search(
        r"### `summary\.json`\s+.*?```json\n(.*?)```", text, re.S
    )
    rating_match = re.search(
        r"### `ratings/<tape_id>\.json`\s+.*?```json\n(.*?)```", text, re.S
    )
    self.assertIsNotNone(summary_match)
    self.assertIsNotNone(rating_match)
    self.assertEmpty(
        validation.summary_errors(json.loads(summary_match.group(1)))
    )
    self.assertEmpty(
        validation.rating_errors(
            json.loads(rating_match.group(1)), tape_id="0001_55cc936f097b"
        )
    )

  def test_rating_errors_accepts_completed_rating(self):
    # Legacy rating omitting optional `unprompted_sec_per_min` and `model_vad`
    # stays valid.
    legacy = _valid_rating("t1")
    self.assertNotIn("unprompted_sec_per_min", legacy)
    self.assertNotIn("model_vad", legacy)
    self.assertEmpty(validation.rating_errors(legacy, tape_id="t1"))
    for value in (None, 0.0, 2.5):
      with self.subTest(unprompted_sec_per_min=value):
        doc = _valid_rating("t1")
        doc["unprompted_sec_per_min"] = value
        self.assertEmpty(validation.rating_errors(doc, tape_id="t1"))

  def test_model_vad_accepts_legacy_and_valid_configs(self):
    legacy_rating = _valid_rating("t1")
    legacy_summary = _valid_summary()
    self.assertNotIn("model_vad", legacy_rating)
    self.assertNotIn("model_vad", legacy_summary)
    self.assertEmpty(validation.rating_errors(legacy_rating, tape_id="t1"))
    self.assertEmpty(validation.summary_errors(legacy_summary))

    valid_configs = (
        (
            "silero_default",
            {
                "backend": "silero",
                "floor_dbfs": -45.0,
                "threshold": 0.5,
                "model_version": "silero_vad_v6.2",
            },
        ),
        (
            "silero_custom_sha256",
            {
                "backend": "silero",
                "floor_dbfs": -45.0,
                "threshold": 1.0,
                "model_version": "custom",
                "model_sha256": "a" * 64,
            },
        ),
        (
            "energy_float",
            {
                "backend": "energy",
                "floor_dbfs": -45.0,
            },
        ),
        (
            "energy_int",
            {
                "backend": "energy",
                "floor_dbfs": -60,
            },
        ),
    )
    for label, model_vad in valid_configs:
      with self.subTest(config=label):
        rating_doc = _valid_rating("t1")
        rating_doc["model_vad"] = model_vad
        self.assertEmpty(validation.rating_errors(rating_doc, tape_id="t1"))

        summary_doc = _valid_summary()
        summary_doc["model_vad"] = model_vad
        self.assertEmpty(validation.summary_errors(summary_doc))

  @parameterized.named_parameters(
      ("not_an_object_str", "silero", "`model_vad` must be a JSON object"),
      ("not_an_object_none", None, "`model_vad` must be a JSON object"),
      ("not_an_object_list", [], "`model_vad` must be a JSON object"),
      (
          "missing_backend",
          {"floor_dbfs": -45.0},
          "model_vad `backend` must be one of",
      ),
      (
          "unknown_backend",
          {"backend": "webrtc", "floor_dbfs": -45.0},
          "model_vad `backend` must be one of",
      ),
      (
          "non_str_backend",
          {"backend": 123, "floor_dbfs": -45.0},
          "model_vad `backend` must be one of",
      ),
      (
          "missing_floor_dbfs",
          {"backend": "energy"},
          "model_vad `floor_dbfs` must be a finite number",
      ),
      (
          "bool_floor_dbfs",
          {"backend": "energy", "floor_dbfs": False},
          "model_vad `floor_dbfs` must be a finite number",
      ),
      (
          "nan_floor_dbfs",
          {"backend": "energy", "floor_dbfs": float("nan")},
          "model_vad `floor_dbfs` must be a finite number",
      ),
      (
          "inf_floor_dbfs",
          {"backend": "energy", "floor_dbfs": float("-inf")},
          "model_vad `floor_dbfs` must be a finite number",
      ),
      (
          "str_floor_dbfs",
          {"backend": "energy", "floor_dbfs": "-45.0"},
          "model_vad `floor_dbfs` must be a finite number",
      ),
      (
          "zero_threshold",
          {"backend": "silero", "floor_dbfs": -45.0, "threshold": 0.0},
          "model_vad `threshold` must be a finite number in (0.0, 1.0]",
      ),
      (
          "negative_threshold",
          {"backend": "silero", "floor_dbfs": -45.0, "threshold": -0.1},
          "model_vad `threshold` must be a finite number in (0.0, 1.0]",
      ),
      (
          "gt_one_threshold",
          {"backend": "silero", "floor_dbfs": -45.0, "threshold": 1.01},
          "model_vad `threshold` must be a finite number in (0.0, 1.0]",
      ),
      (
          "bool_threshold",
          {"backend": "silero", "floor_dbfs": -45.0, "threshold": True},
          "model_vad `threshold` must be a finite number in (0.0, 1.0]",
      ),
      (
          "nan_threshold",
          {"backend": "silero", "floor_dbfs": -45.0, "threshold": float("nan")},
          "model_vad `threshold` must be a finite number in (0.0, 1.0]",
      ),
      (
          "inf_threshold",
          {"backend": "silero", "floor_dbfs": -45.0, "threshold": float("inf")},
          "model_vad `threshold` must be a finite number in (0.0, 1.0]",
      ),
      (
          "str_threshold",
          {"backend": "silero", "floor_dbfs": -45.0, "threshold": "0.5"},
          "model_vad `threshold` must be a finite number in (0.0, 1.0]",
      ),
      (
          "none_threshold",
          {"backend": "silero", "floor_dbfs": -45.0, "threshold": None},
          "model_vad `threshold` must be a finite number in (0.0, 1.0]",
      ),
      (
          "empty_model_version",
          {"backend": "silero", "floor_dbfs": -45.0, "model_version": ""},
          "model_vad `model_version` must be non-empty text",
      ),
      (
          "blank_model_version",
          {"backend": "silero", "floor_dbfs": -45.0, "model_version": "   "},
          "model_vad `model_version` must be non-empty text",
      ),
      (
          "non_str_model_version",
          {"backend": "silero", "floor_dbfs": -45.0, "model_version": 6},
          "model_vad `model_version` must be non-empty text",
      ),
      (
          "empty_model_sha256",
          {"backend": "silero", "floor_dbfs": -45.0, "model_sha256": ""},
          "model_vad `model_sha256` must be non-empty text",
      ),
      (
          "blank_model_sha256",
          {"backend": "silero", "floor_dbfs": -45.0, "model_sha256": " \t "},
          "model_vad `model_sha256` must be non-empty text",
      ),
      (
          "non_str_model_sha256",
          {"backend": "silero", "floor_dbfs": -45.0, "model_sha256": 123},
          "model_vad `model_sha256` must be non-empty text",
      ),
  )
  def test_model_vad_rejects_invalid_fields_in_rating_and_summary(
      self, model_vad: Any, expected: str
  ):
    with self.subTest("rating_errors"):
      rating_doc = _valid_rating("t1")
      rating_doc["model_vad"] = model_vad
      r_errors = validation.rating_errors(rating_doc, tape_id="t1")
      self.assertTrue(any(expected in e for e in r_errors), r_errors)

    with self.subTest("summary_errors"):
      summary_doc = _valid_summary()
      summary_doc["model_vad"] = model_vad
      s_errors = validation.summary_errors(summary_doc)
      self.assertTrue(any(expected in e for e in s_errors), s_errors)

  def test_rating_errors_accepts_failed_rating(self):
    failed = {
        "format_version": 1,
        "tape_id": "t2",
        "status": "failed",
        "error": "missing output.wav",
        "judge": {"judge": "mock", "model": "mock"},
    }
    self.assertEmpty(validation.rating_errors(failed, tape_id="t2"))

  @parameterized.named_parameters(
      ("non_object", [], "rating.json must hold a JSON object"),
      (
          "bad_version",
          lambda r: r.update(format_version=9),
          "unsupported format_version 9",
      ),
      (
          "unknown_rating_key",
          lambda r: r.update(extra_field=1),
          "unexpected key(s) ['extra_field']",
      ),
      (
          "empty_tape_id",
          lambda r: r.update(tape_id=" "),
          "`tape_id` must be non-empty text",
      ),
      (
          "bad_status",
          lambda r: r.update(status="pending"),
          "`status` must be one of",
      ),
      (
          "bad_error_type",
          lambda r: r.update(error=123),
          "`error` must be a string",
      ),
      (
          "judge_not_object",
          lambda r: r.update(judge="mock"),
          "`judge` must be a JSON object",
      ),
      (
          "judge_leaks_api_key",
          lambda r: r["judge"].update(api_key="secret"),
          "`judge` must not contain `api_key`",
      ),
      (
          "bad_voiced",
          lambda r: r.update(voiced=1),
          "`voiced` must be a boolean",
      ),
      (
          "nan_unprompted",
          lambda r: r.update(unprompted_per_min=float("nan")),
          "`unprompted_per_min` must be a number or null",
      ),
      (
          "nan_unprompted_sec",
          lambda r: r.update(unprompted_sec_per_min=float("nan")),
          "`unprompted_sec_per_min` must be a number or null",
      ),
      (
          "inf_unprompted_sec",
          lambda r: r.update(unprompted_sec_per_min=float("inf")),
          "`unprompted_sec_per_min` must be a number or null",
      ),
      (
          "bool_unprompted_sec",
          lambda r: r.update(unprompted_sec_per_min=True),
          "`unprompted_sec_per_min` must be a number or null",
      ),
      (
          "str_unprompted_sec",
          lambda r: r.update(unprompted_sec_per_min="1.0"),
          "`unprompted_sec_per_min` must be a number or null",
      ),
      (
          "bad_timeline",
          lambda r: r.update(timeline=[]),
          "`timeline` must be a string",
      ),
      (
          "bad_user_lines_type",
          lambda r: r.update(user_lines="bad"),
          "`user_lines` must be a list",
      ),
      (
          "bad_user_line_item",
          lambda r: r["user_lines"].append({"span": "00:00.00-00:01.00"}),
          "user_lines[0]: `text` must be a string",
      ),
      (
          "unknown_user_line_key",
          lambda r: r["user_lines"].append({
              "span": "00:00.00-00:01.00",
              "text": "a",
              "heard": "a",
              "errors": 0,
              "words": 1,
              "extra": 1,
          }),
          "user_lines[0]: unexpected key(s) ['extra']",
      ),
      (
          "missing_records_on_completed",
          lambda r: r.pop("records"),
          "`records` must be a list",
      ),
      (
          "bad_record_scenario",
          lambda r: r["records"][0].update(scenario="unknown"),
          "records[0]: `scenario` must be one of",
      ),
      (
          "unknown_record_key_kind",
          lambda r: r["records"][0].update(kind="decoy"),
          "records[0]: unexpected key(s) ['kind']",
      ),
      (
          "bool_signal_value",
          lambda r: r["records"][0]["signals"].update(correct=True),
          "records[0]: signal 'correct' must be a finite number",
      ),
      (
          "bad_fdb_tag",
          lambda r: r["records"][0].update(fdb_tag="C_INVALID"),
          "records[0]: `fdb_tag` must be one of",
      ),
  )
  def test_rating_errors_rejects_invalid_fields(self, mutate, expected):
    if callable(mutate):
      raw: Any = _valid_rating("t1")
      mutate(raw)
    else:
      raw = mutate
    errors = validation.rating_errors(raw)
    self.assertTrue(any(expected in e for e in errors), errors)

  def test_rating_errors_checks_tape_id_matches_filename(self):
    errors = validation.rating_errors(_valid_rating("t1"), tape_id="t2")
    self.assertEqual(
        errors,
        ["t2.json: `tape_id` 't1' does not match the file name 't2'"],
    )

  @parameterized.named_parameters(
      ("non_object", [], "summary.json must hold a JSON object"),
      (
          "bad_version",
          lambda s: s.update(format_version=False),
          "unsupported format_version False",
      ),
      (
          "judge_leaks_api_key",
          lambda s: s["judge"].update(api_key="secret"),
          "`judge` must not contain `api_key`",
      ),
      (
          "unknown_summary_key",
          lambda s: s.update(extra=1),
          "unexpected key(s) ['extra']",
      ),
      (
          "unknown_count_key",
          lambda s: s["counts"].update(extra=0),
          "counts: unexpected key(s) ['extra']",
      ),
      (
          "missing_count_key",
          lambda s: s["counts"].pop("num_judge_errors"),
          "counts `num_judge_errors` must be a non-negative integer",
      ),
      (
          "negative_count",
          lambda s: s["counts"].update(num_failed_rollouts=-1),
          "counts `num_failed_rollouts` must be a non-negative integer",
      ),
      (
          "inf_metric",
          lambda s: s["metrics"].update(x=float("inf")),
          "metrics['x'] must be a finite number",
      ),
      (
          "bad_failed_tapes",
          lambda s: s.update(failed_tapes={"": 1}),
          "failed_tapes[''] must map a tape_id to a string",
      ),
  )
  def test_summary_errors_rejects_invalid_fields(self, mutate, expected):
    if callable(mutate):
      raw: Any = _valid_summary()
      mutate(raw)
    else:
      raw = mutate
    errors = validation.summary_errors(raw)
    self.assertTrue(any(expected in e for e in errors), errors)

  def test_validate_ratings_dir_raises_on_missing_directory(self):
    with self.assertRaises(NotADirectoryError):
      validation.validate_ratings_dir(os.path.join(self.ratings_dir, "missing"))

  def test_validate_ratings_dir_reports_missing_ratings_subdir(self):
    self.assertEqual(
        validation.validate_ratings_dir(self.ratings_dir),
        {"ratings": ["missing ratings/ directory"]},
    )

  def test_validate_ratings_dir_reports_empty_ratings_subdir(self):
    os.makedirs(os.path.join(self.ratings_dir, schemas.RATINGS_DIRNAME))
    self.assertEqual(
        validation.validate_ratings_dir(self.ratings_dir),
        {"ratings": ["no rating files in ratings/"]},
    )

  def test_validate_ratings_dir_rejects_empty_tape_ids_filter(self):
    per_tape = os.path.join(self.ratings_dir, schemas.RATINGS_DIRNAME)
    test_utils.write_json(
        os.path.join(per_tape, "t1.json"), _valid_rating("t1")
    )
    self.assertEqual(
        validation.validate_ratings_dir(self.ratings_dir, []),
        {"ratings": ["no tape ids specified"]},
    )

  def test_list_rating_ids_and_read_rating_validate_single_file(self):
    per_tape = os.path.join(self.ratings_dir, schemas.RATINGS_DIRNAME)
    path = os.path.join(per_tape, "t1.json")
    test_utils.write_json(path, _valid_rating("t1"))
    open(os.path.join(per_tape, ".hidden.json"), "w").close()
    open(os.path.join(per_tape, "t1.json.tmp"), "w").close()

    self.assertEqual(validation.list_rating_ids(self.ratings_dir), ["t1"])
    self.assertEqual(validation.read_rating(path)["tape_id"], "t1")
    with self.assertRaises(validation.FormatError):
      validation.read_rating(path, tape_id="other")

  def test_validate_ratings_dir_accepts_valid_layout_and_ignores_temp_files(
      self,
  ):
    per_tape = os.path.join(self.ratings_dir, schemas.RATINGS_DIRNAME)
    test_utils.write_json(
        os.path.join(per_tape, "t1.json"), _valid_rating("t1")
    )
    test_utils.write_json(
        os.path.join(self.ratings_dir, schemas.SUMMARY_FILENAME),
        _valid_summary(),
    )
    open(os.path.join(self.ratings_dir, ".hidden"), "w").close()
    open(os.path.join(per_tape, "t1.json.tmp"), "w").close()
    self.assertEmpty(validation.validate_ratings_dir(self.ratings_dir))

  def test_validate_ratings_dir_reports_missing_requested_tape_id(self):
    per_tape = os.path.join(self.ratings_dir, schemas.RATINGS_DIRNAME)
    test_utils.write_json(
        os.path.join(per_tape, "t1.json"), _valid_rating("t1")
    )
    self.assertEqual(
        validation.validate_ratings_dir(self.ratings_dir, ["t1", "t2"]),
        {"t2": ["missing ratings/t2.json"]},
    )

  def test_validate_ratings_dir_rejects_unexpected_root_and_subdir_entries(
      self,
  ):
    per_tape = os.path.join(self.ratings_dir, schemas.RATINGS_DIRNAME)
    test_utils.write_json(
        os.path.join(per_tape, "t1.json"), _valid_rating("t1")
    )
    open(os.path.join(self.ratings_dir, "stray.txt"), "w").close()
    open(os.path.join(per_tape, "notes.txt"), "w").close()
    problems = validation.validate_ratings_dir(self.ratings_dir)
    self.assertIn("stray.txt", problems)
    self.assertIn("ratings/notes.txt", problems)

  def test_validate_ratings_dir_reports_invalid_summary_json(self):
    per_tape = os.path.join(self.ratings_dir, schemas.RATINGS_DIRNAME)
    test_utils.write_json(
        os.path.join(per_tape, "t1.json"), _valid_rating("t1")
    )
    bad_summary = _valid_summary()
    del bad_summary["counts"]
    test_utils.write_json(
        os.path.join(self.ratings_dir, schemas.SUMMARY_FILENAME), bad_summary
    )
    problems = validation.validate_ratings_dir(self.ratings_dir)
    self.assertIn(schemas.SUMMARY_FILENAME, problems)

  def test_validate_ratings_dir_reports_corrupt_and_invalid_per_tape_files(
      self,
  ):
    per_tape = os.path.join(self.ratings_dir, schemas.RATINGS_DIRNAME)
    os.makedirs(per_tape, exist_ok=True)
    with open(os.path.join(per_tape, "t1.json"), "wt", encoding="utf-8") as f:
      f.write("{corrupt")
    bad_rating = _valid_rating("wrong_id")
    test_utils.write_json(os.path.join(per_tape, "t2.json"), bad_rating)
    problems = validation.validate_ratings_dir(self.ratings_dir)
    self.assertIn("t1", problems)
    self.assertIn("t2", problems)

  def test_facts_and_guidance_boundary_record_validation(self):
    raw = test_utils.expectations()
    raw["facts"] = [{
        "id": "step_1",
        "kind": "step_done",
        "what": "Seat lid.",
        "first_seen_s": 1.0,
        "done_s": 5.0,
    }]
    raw["expectations"][0]["facts"] = ["step_1"]
    self.assertEmpty(validation.expectations_errors(raw))

    bad_fact = copy.deepcopy(raw)
    bad_fact["facts"] = [{"id": "", "done_s": "nope"}]
    self.assertNotEmpty(validation.expectations_errors(bad_fact))

    bad_exp_facts = copy.deepcopy(raw)
    bad_exp_facts["expectations"][0]["facts"] = "step_1"
    self.assertNotEmpty(validation.expectations_errors(bad_exp_facts))

    valid_doc = _valid_rating("t1")
    valid_doc["records"] = [{
        "id": "g/e0",
        "scenario": "visual_event",
        "step_boundary": {"k": 0, "at": "00:04.00"},
        "outcome": "good",
        "verdict": "correct_next",
        "span": "00:04.20-00:05.00",
        "earlier_span": None,
        "reasoning": "gave step 0",
        "labels": {"subtype": "guidance"},
        "signals": {"on_time": 1.0, "correct": 1.0, "correct_on_time": 1.0},
    }]
    self.assertEmpty(validation.rating_errors(valid_doc, tape_id="t1"))

    bad_outcome = copy.deepcopy(valid_doc)
    bad_outcome["records"][0]["outcome"] = "bogus"
    self.assertNotEmpty(validation.rating_errors(bad_outcome, tape_id="t1"))

    bad_verdict = copy.deepcopy(valid_doc)
    bad_verdict["records"][0]["verdict"] = "bogus"
    self.assertNotEmpty(validation.rating_errors(bad_verdict, tape_id="t1"))


if __name__ == "__main__":
  absltest.main()
