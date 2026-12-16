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

"""Tests for parsing expectations and transcripts."""

from __future__ import annotations

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import schemas
from liveav_bench import test_utils


class ExpectationTest(absltest.TestCase):

  def test_judge_span_falls_back_to_piece_bounds(self):
    # The barge-in window has reply timing but no from_s / to_s, so the span the
    # judge reads runs from the carrier's start to the barge-in's end.
    barge_in = schemas.Tape.from_dict(test_utils.expectations()).expectations[0]

    self.assertEqual((barge_in.from_s, barge_in.to_s), (1.0, 7.0))
    self.assertEqual(barge_in.window_kind, "reply")
    self.assertEqual(barge_in.window["reply_from_s"], 7.0)

  def test_explicit_window_and_event_time_win(self):
    watch = schemas.Tape.from_dict(test_utils.expectations()).expectations[2]

    self.assertEqual((watch.from_s, watch.to_s), (23.0, 29.0))
    self.assertEqual(watch.event_first_seen_s, 24.0)

  def test_voiced_bounds_default_to_the_piece_span(self):
    barge_in = schemas.Tape.from_dict(test_utils.expectations()).expectations[0]
    piece = barge_in.pieces[1]  # Written without first/last_voiced_s.

    self.assertEqual((piece.first_voiced_s, piece.last_voiced_s), (5.0, 7.0))

  def test_labels_are_strings_and_keep_empty_values(self):
    raw = test_utils.expectations()
    raw["expectations"][0]["snr_db"] = None  # A clean event has no SNR.
    raw["expectations"][0]["gain_db"] = -8.5

    barge_in = schemas.Tape.from_dict(raw).expectations[0]

    self.assertEqual(
        barge_in.labels,
        {
            "floor": "model_speaking",
            "barge_in_kind": "direct_question",
            "snr_db": "None",
            "gain_db": "-8.5",
        },
    )

  def test_user_pieces_filters_out_bystanders(self):
    raw = test_utils.expectations()
    raw["expectations"][2]["pieces"].append({
        "name": "bg_line",
        "who": "other",
        "text": "Next on channel four.",
        "start_s": 20.0,
        "end_s": 21.0,
    })

    watch = schemas.Tape.from_dict(raw).expectations[2]

    self.assertEqual([p.name for p in watch.user_pieces], ["watch_request"])
    self.assertIsNone(watch.check_in)

  def test_parses_events_quiet_windows_and_check_in(self):
    raw = test_utils.expectations()
    raw["expectations"].extend([
        {
            "id": "guidance_04",
            "scenario": "visual_event",
            "subtype": "guidance",
            "floor": "silent",
            "judge": "call_out",
            "hint": "Gives both steps on time.",
            "pieces": [{
                "name": "request",
                "who": "user",
                "text": "Guide me through seating the lid.",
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
                    "window": {
                        "kind": "call_out",
                        "from_s": 12.0,
                        "to_s": 18.0,
                    },
                    "hint": "Says to screw the lid on.",
                },
            ],
        },
        {
            "id": "mistake_05",
            "scenario": "visual_event",
            "subtype": "mistake",
            "floor": "user_speaking",
            "judge": "call_out",
            "hint": "Flags the reversed bracket.",
            "event_first_seen_s": 22.0,
            "quiet_windows": [{"from_s": 19.0, "to_s": 21.0}],
            "pieces": [
                {
                    "name": "rule_remark",
                    "who": "user",
                    "text": "Tell me if I flip the bracket.",
                    "start_s": 17.0,
                    "end_s": 18.5,
                },
                {
                    "name": "check_in",
                    "who": "user",
                    "text": "How does that look?",
                    "start_s": 24.0,
                    "end_s": 25.5,
                },
            ],
            "window": {"kind": "call_out", "from_s": 21.0, "to_s": 27.0},
        },
    ])

    tape = schemas.Tape.from_dict(raw)
    guidance, mistake = tape.expectations[3], tape.expectations[4]

    self.assertIsNone(guidance.event_first_seen_s)
    self.assertEqual(
        guidance.events,
        (
            schemas.Event("e1", 6.0, 5.0, 11.0, "Says to seat the lid."),
            schemas.Event("e2", 13.0, 12.0, 18.0, "Says to screw the lid on."),
        ),
    )
    self.assertEqual(mistake.floor, "user_speaking")
    self.assertEqual(mistake.labels["floor"], "user_speaking")
    self.assertEqual(mistake.quiet_windows, (schemas.QuietWindow(19.0, 21.0),))
    self.assertIsNotNone(mistake.check_in)
    self.assertEqual(mistake.check_in.text, "How does that look?")


class TranscriptTest(absltest.TestCase):

  def test_round_trips_transcript_json(self):
    raw = {
        "text": "it is green",
        "words": [
            {"text": "it", "start_s": 7.2, "end_s": 7.3},
            {"text": "is", "start_s": 7.3, "end_s": 7.4},
            {"text": "green", "start_s": 7.4, "end_s": 7.9},
        ],
    }

    transcript = schemas.Transcript.from_dict(raw)

    self.assertEqual(transcript.words[2], schemas.Word("green", 7.4, 7.9))
    self.assertEqual(transcript.to_dict(), raw)


class ToStepTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("start", 0.0, 0),
      ("exact_step", 53.6, 268),
      ("rounds_down", 0.29, 1),
      ("rounds_up", 0.31, 2),
  )
  def test_maps_seconds_to_the_200ms_grid(self, seconds, step):
    self.assertEqual(schemas.to_step(seconds), step)


class RatingConstantsTest(absltest.TestCase):

  def test_rating_filenames_and_statuses(self):
    self.assertEqual(schemas.SUMMARY_FILENAME, "summary.json")
    self.assertEqual(schemas.RATINGS_DIRNAME, "ratings")
    self.assertEqual(schemas.RATING_STATUSES, ("completed", "failed"))

  def test_fact_event_and_guidance_constants(self):
    fact = schemas.Fact.from_dict({
        "id": "step_1",
        "kind": "step_done",
        "what": "Seat the lid.",
        "text": "LOCK",
        "task": "cup",
        "first_seen_s": 5.0,
        "last_seen_s": 12.0,
        "done_s": 12.0,
    })
    self.assertEqual(fact.id, "step_1")
    self.assertEqual(fact.kind, "step_done")
    self.assertEqual(fact.done_s, 12.0)
    self.assertIsNone(
        schemas.Fact.from_dict({"id": "f0", "done_s": None}).done_s
    )
    ev = schemas.Event.from_dict({
        "id": "e1",
        "t_s": 6.0,
        "fact": "step_1",
        "window": {"kind": "call_out", "from_s": 5.0, "to_s": 11.0},
        "hint": "Turn knob.",
    })
    self.assertEqual(ev.fact, "step_1")
    self.assertIn("correct_next", schemas.BOUNDARY_VERDICTS)
    self.assertIn("good", schemas.BOUNDARY_OUTCOMES)


if __name__ == "__main__":
  absltest.main()
