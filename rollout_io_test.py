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

"""Tests for `rollout_io` transcript I/O, event alignment, and timelines."""

from __future__ import annotations

import dataclasses
import json
import os
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import audio_io
from liveav_bench import dataset
from liveav_bench import rollout_io
from liveav_bench import schemas
from liveav_bench import test_utils
from liveav_bench import validation

_SAMPLE_RATE = 24000
_BYTES_PER_SEC = _SAMPLE_RATE * 2


def _write_events(rollout_dir: str, events: list[dict[str, Any]]) -> str:
  os.makedirs(rollout_dir, exist_ok=True)
  path = os.path.join(rollout_dir, schemas.EVENTS_FILENAME)
  with open(path, "wt", encoding="utf-8") as f:
    for event in events:
      f.write(json.dumps(event) + "\n")
  return path


def _write_silent_wav(path: str, duration_s: float = 1.0) -> None:
  os.makedirs(os.path.dirname(path), exist_ok=True)
  pcm = bytes(round(duration_s * _SAMPLE_RATE) * 2)
  audio_io.write_pcm16(path, pcm, _SAMPLE_RATE)


def _write_voiced_wav(path: str, duration_s: float = 1.0) -> None:
  os.makedirs(os.path.dirname(path), exist_ok=True)
  raw_exp = test_utils.expectations()
  pcm = test_utils.user_audio(raw_exp)
  audio_io.write_pcm16(
      path, pcm[: round(duration_s * _SAMPLE_RATE) * 2], _SAMPLE_RATE
  )


def _sample_rollout() -> rollout_io.RolloutData:
  texts = [""] * 50
  texts[5] = "Model"
  texts[6] = "reply"
  texts[30] = "Late"
  return rollout_io.RolloutData(
      tape_id="t1",
      n_steps=50,
      texts=tuple(texts),
      segments=(
          rollout_io.Segment(start_step=5, end_step=10, text="Model reply"),
          rollout_io.Segment(start_step=30, end_step=35, text="Late"),
      ),
      heard=("",) * 50,
      heard_spans=(
          rollout_io.Segment(start_step=5, end_step=8, text="Heard user"),
      ),
      has_input_transcript=True,
      user_spans=(
          rollout_io.Segment(start_step=5, end_step=9, text="Tape user"),
      ),
      model_audio=None,
      model_sample_rate=0,
      user_audio=None,
      user_sample_rate=0,
  )


class ReadWriteTranscriptTest(parameterized.TestCase):

  def test_write_and_read_transcript_round_trip(self):
    root = self.create_tempdir().full_path
    path = os.path.join(root, schemas.TRANSCRIPT_FILENAME)
    transcript = schemas.Transcript.from_words([
        schemas.Word(text="It", start_s=1.2, end_s=1.4),
        schemas.Word(text="is", start_s=1.4, end_s=1.6),
        schemas.Word(text="green.", start_s=1.6, end_s=2.0),
    ])

    rollout_io.write_transcript(path, transcript)

    raw = dataset.read_json(path)
    self.assertEqual(raw["format_version"], schemas.FORMAT_VERSION)
    self.assertEqual(raw["text"], "It is green.")
    self.assertLen(raw["words"], 3)
    self.assertEqual(rollout_io.read_transcript(path), transcript)

  @parameterized.named_parameters(
      ("invalid_json", "{not json"),
      ("non_object", "[1, 2, 3]"),
      (
          "unsupported_version",
          json.dumps({"format_version": 99, "text": "", "words": []}),
      ),
      (
          "bool_version",
          json.dumps({"format_version": True, "text": "", "words": []}),
      ),
      ("missing_words", json.dumps({"format_version": 1, "text": "hi"})),
      (
          "inverted_word_span",
          json.dumps({
              "format_version": 1,
              "text": "hi",
              "words": [{"text": "hi", "start_s": 2.0, "end_s": 1.0}],
          }),
      ),
  )
  def test_read_transcript_rejects_malformed_file(self, content: str):
    root = self.create_tempdir().full_path
    path = os.path.join(root, schemas.TRANSCRIPT_FILENAME)
    with open(path, "wt", encoding="utf-8") as f:
      f.write(content)

    with self.assertRaises(validation.FormatError):
      rollout_io.read_transcript(path)

  def test_write_transcript_uses_atomic_json_writer(self):
    root = self.create_tempdir().full_path
    path = os.path.join(root, schemas.TRANSCRIPT_FILENAME)
    transcript = schemas.Transcript(text="ok", words=())

    with mock.patch.object(
        dataset, "write_json_atomic", wraps=dataset.write_json_atomic
    ) as spy:
      rollout_io.write_transcript(path, transcript)

    spy.assert_called_once_with(
        path,
        {"format_version": schemas.FORMAT_VERSION, "text": "ok", "words": []},
    )


class ReadEventsTest(parameterized.TestCase):

  def test_read_events_skips_blank_lines_and_preserves_order(self):
    root = self.create_tempdir().full_path
    path = os.path.join(root, schemas.EVENTS_FILENAME)
    with open(path, "wt", encoding="utf-8") as f:
      f.write('{"t_sec": 0.0, "type": "session_start"}\n')
      f.write("   \n")
      f.write('{"t_sec": 1.25, "type": "output_transcript", "text": "Hi"}\n')

    events = rollout_io.read_events(path)

    self.assertEqual(
        events,
        [
            {"t_sec": 0.0, "type": "session_start"},
            {"t_sec": 1.25, "type": "output_transcript", "text": "Hi"},
        ],
    )

  @parameterized.named_parameters(
      ("invalid_json", b'{"t_sec": 0.0}\n{broken\n'),
      ("non_object_line", b'{"t_sec": 0.0}\n[1, 2]\n'),
      ("missing_t_sec", b'{"type": "session_start"}\n'),
      ("null_t_sec", b'{"t_sec": null, "type": "session_start"}\n'),
      ("bool_t_sec", b'{"t_sec": true, "type": "session_start"}\n'),
      ("string_t_sec", b'{"t_sec": "1.0", "type": "session_start"}\n'),
      ("invalid_utf8", b"\xff\xfe\n"),
  )
  def test_read_events_rejects_corrupt_lines(self, raw_bytes: bytes):
    root = self.create_tempdir().full_path
    path = os.path.join(root, schemas.EVENTS_FILENAME)
    with open(path, "wb") as f:
      f.write(raw_bytes)

    with self.assertRaises(validation.FormatError):
      rollout_io.read_events(path)


class TranscriptFromEventsTest(parameterized.TestCase):

  @parameterized.parameters(0, -16000)
  def test_rejects_non_positive_sample_rate(self, bad_rate: int):
    with self.assertRaises(ValueError):
      rollout_io.transcript_from_events([], bad_rate)

  def test_joins_sentencepiece_fragments_without_inserting_spaces(self):
    # "Hello, world!" is 13 chars over [1.0, 2.3] (1.3s -> 0.1s/char).
    events = [
        {
            "t_sec": 1.0,
            "type": "audio",
            "play_at_s": 1.0,
            "bytes": round(1.3 * _BYTES_PER_SEC),
        },
        {"t_sec": 1.05, "type": "output_transcript", "text": "Hel"},
        {"t_sec": 1.20, "type": "output_transcript", "text": "lo,"},
        {"t_sec": 1.50, "type": "output_transcript", "text": " wor"},
        {"t_sec": 1.80, "type": "output_transcript", "text": "ld!"},
        {"t_sec": 2.3, "type": "turn_complete"},
    ]

    transcript = rollout_io.transcript_from_events(events, _SAMPLE_RATE)

    self.assertEqual(transcript.text, "Hello, world!")
    self.assertEqual(
        transcript.words,
        (
            schemas.Word(text="Hello,", start_s=1.0, end_s=1.6),
            schemas.Word(text="world!", start_s=1.7, end_s=2.3),
        ),
    )

  def test_interrupted_clips_open_turn_words_and_drops_post_cut_words(self):
    # "alpha beta gamma" = 16 chars across unclipped [1.0, 4.2] (0.2s/char):
    # alpha: [0, 5] -> [1.0, 2.0]
    # beta:  [6, 10] -> [2.2, 3.0] -> clipped at 2.6 -> [2.2, 2.6]
    # gamma: [11, 16] -> [3.2, 4.2] -> dropped (start_s 3.2 >= 2.6)
    events = [
        {
            "t_sec": 1.0,
            "type": "audio",
            "play_at_s": 1.0,
            "bytes": round(3.2 * _BYTES_PER_SEC),
        },
        {
            "t_sec": 1.1,
            "type": "output_transcript",
            "text": "alpha beta gamma",
        },
        {"t_sec": 2.6, "type": "interrupted"},
    ]

    transcript = rollout_io.transcript_from_events(events, _SAMPLE_RATE)

    self.assertEqual(transcript.text, "alpha beta")
    self.assertEqual(
        transcript.words,
        (
            schemas.Word(text="alpha", start_s=1.0, end_s=2.0),
            schemas.Word(text="beta", start_s=2.2, end_s=2.6),
        ),
    )

  def test_interrupted_drops_word_rounding_onto_cut_timestamp(self):
    # "a b" (3 chars) across [0.0, 3.0]: "b" starts at 2.0; interrupt at 2.00004
    # rounds to 2.0, so "b" is dropped instead of emitting [2.0, 2.0].
    events = [
        {
            "t_sec": 0.0,
            "type": "audio",
            "play_at_s": 0.0,
            "bytes": 3 * _BYTES_PER_SEC,
        },
        {"t_sec": 0.1, "type": "output_transcript", "text": "a b"},
        {"t_sec": 2.00004, "type": "interrupted"},
    ]

    transcript = rollout_io.transcript_from_events(events, _SAMPLE_RATE)

    self.assertEqual(transcript.text, "a")
    self.assertEqual(
        transcript.words, (schemas.Word(text="a", start_s=0.0, end_s=1.0),)
    )

  def test_interrupted_without_t_sec_defaults_to_zero_cut(self):
    events = [
        {
            "t_sec": 1.0,
            "type": "audio",
            "play_at_s": 1.0,
            "bytes": _BYTES_PER_SEC,
        },
        {"t_sec": 1.0, "type": "output_transcript", "text": "queued"},
        {"type": "interrupted"},
    ]

    transcript = rollout_io.transcript_from_events(events, _SAMPLE_RATE)

    self.assertEqual(transcript, schemas.Transcript(text="", words=()))

  def test_interrupted_drops_queued_future_turns_and_clips_earlier_turn(self):
    # Turn 1 queued [1.0, 3.0] ("aa bb", 5 chars -> "aa" [1.0, 1.8],
    # "bb" [2.2, 3.0]), Turn 2 queued [3.0, 5.0] ("cc"), Turn 3 open [5.0, 7.0]
    # ("dd"), interrupted at t_sec = 2.5.
    events = [
        {
            "t_sec": 0.9,
            "type": "audio",
            "play_at_s": 1.0,
            "bytes": 2 * _BYTES_PER_SEC,
        },
        {"t_sec": 0.95, "type": "output_transcript", "text": "aa bb"},
        {"t_sec": 1.0, "type": "turn_complete"},
        {
            "t_sec": 1.1,
            "type": "audio",
            "play_at_s": 3.0,
            "bytes": 2 * _BYTES_PER_SEC,
        },
        {"t_sec": 1.15, "type": "output_transcript", "text": "cc"},
        {"t_sec": 1.2, "type": "turn_complete"},
        {
            "t_sec": 1.3,
            "type": "audio",
            "play_at_s": 5.0,
            "bytes": 2 * _BYTES_PER_SEC,
        },
        {"t_sec": 1.35, "type": "output_transcript", "text": "dd"},
        {"t_sec": 2.5, "type": "interrupted"},
    ]

    transcript = rollout_io.transcript_from_events(events, _SAMPLE_RATE)

    self.assertEqual(transcript.text, "aa bb")
    self.assertEqual(
        transcript.words,
        (
            schemas.Word(text="aa", start_s=1.0, end_s=1.8),
            schemas.Word(text="bb", start_s=2.2, end_s=2.5),
        ),
    )

  def test_session_start_closes_prior_turn_independently(self):
    events = [
        {
            "t_sec": 1.0,
            "type": "audio",
            "play_at_s": 1.0,
            "bytes": _BYTES_PER_SEC,
        },
        {"t_sec": 1.0, "type": "output_transcript", "text": "one"},
        {"t_sec": 4.0, "type": "session_start", "resumed": True},
        {
            "t_sec": 5.0,
            "type": "audio",
            "play_at_s": 5.0,
            "bytes": _BYTES_PER_SEC,
        },
        {"t_sec": 5.0, "type": "output_transcript", "text": "two"},
        {"t_sec": 6.0, "type": "turn_complete"},
    ]

    transcript = rollout_io.transcript_from_events(events, _SAMPLE_RATE)

    self.assertEqual(
        transcript.words,
        (
            schemas.Word(text="one", start_s=1.0, end_s=2.0),
            schemas.Word(text="two", start_s=5.0, end_s=6.0),
        ),
    )

  def test_text_only_turn_anchors_to_first_non_whitespace_fragment(self):
    events = [
        {"t_sec": 0.1, "type": "output_transcript", "text": "   "},
        {"t_sec": 0.2, "type": "turn_complete"},
        {"t_sec": 0.5, "type": "output_transcript", "text": ""},
        {"t_sec": 0.9, "type": "output_transcript", "text": "  \n "},
        {"t_sec": 2.4, "type": "output_transcript", "text": " hello"},
        {"t_sec": 2.8, "type": "output_transcript", "text": " world"},
        {"t_sec": 3.0, "type": "turn_complete"},
    ]

    transcript = rollout_io.transcript_from_events(events, _SAMPLE_RATE)

    self.assertEqual(transcript.text, "hello world")
    self.assertEqual(
        transcript.words,
        (
            schemas.Word(text="hello", start_s=2.4, end_s=2.4),
            schemas.Word(text="world", start_s=2.4, end_s=2.4),
        ),
    )


class MergeStepsTest(absltest.TestCase):

  def test_merge_steps_joins_gaps_up_to_three_steps_and_splits_four(self):
    # Steps: 0="one", 1..3="", 4="two" (gap 3 -> merged [0, 5)),
    #        5..8="" (gap 4 -> split), 9="three" ([9, 10)).
    steps = ["one", "", "", "", "two", "", "", "", "", "three"]

    segments = rollout_io.merge_steps(steps, max_gap_steps=3)

    self.assertEqual(
        segments,
        (
            rollout_io.Segment(start_step=0, end_step=5, text="one two"),
            rollout_io.Segment(start_step=9, end_step=10, text="three"),
        ),
    )

  def test_merge_steps_empty_separator_joins_subwords_and_separates_gaps(self):
    steps = ["Des", "cribe", "", "the", " rug."]

    segments = rollout_io.merge_steps(steps, separator="")

    self.assertEqual(
        segments,
        (
            rollout_io.Segment(
                start_step=0, end_step=5, text="Describe the rug."
            ),
        ),
    )

  def test_merge_steps_rejects_negative_max_gap(self):
    with self.assertRaises(ValueError):
      rollout_io.merge_steps(["a"], max_gap_steps=-1)


class HasTranscriptSourceTest(absltest.TestCase):

  def test_returns_false_for_empty_directory(self):
    rollout_dir = os.path.join(self.create_tempdir().full_path, "empty")
    os.makedirs(rollout_dir)

    self.assertFalse(rollout_io.has_transcript_source(rollout_dir))

  def test_returns_false_when_error_json_exists(self):
    rollout_dir = os.path.join(self.create_tempdir().full_path, "errored")
    _write_events(
        rollout_dir,
        [{"t_sec": 1.0, "type": "output_transcript", "text": "partial"}],
    )
    test_utils.write_json(
        os.path.join(rollout_dir, schemas.ERROR_FILENAME),
        {"format_version": 1, "tape_id": "errored", "error": "dropped"},
    )

    self.assertFalse(rollout_io.has_transcript_source(rollout_dir))

  def test_returns_true_when_transcript_json_exists(self):
    rollout_dir = os.path.join(self.create_tempdir().full_path, "tx")
    os.makedirs(rollout_dir)
    rollout_io.write_transcript(
        os.path.join(rollout_dir, schemas.TRANSCRIPT_FILENAME),
        schemas.Transcript(text="", words=()),
    )

    self.assertTrue(rollout_io.has_transcript_source(rollout_dir))

  def test_returns_true_when_events_have_output_transcript(self):
    rollout_dir = os.path.join(self.create_tempdir().full_path, "events_tx")
    _write_voiced_wav(
        os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME), duration_s=3.0
    )
    _write_events(
        rollout_dir,
        [{"t_sec": 1.0, "type": "output_transcript", "text": "Green."}],
    )

    self.assertTrue(rollout_io.has_transcript_source(rollout_dir))

  def test_returns_false_for_voiced_wav_with_audio_only_events(self):
    rollout_dir = os.path.join(self.create_tempdir().full_path, "audio_only")
    _write_voiced_wav(
        os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME), duration_s=3.0
    )
    _write_events(
        rollout_dir,
        [
            {"t_sec": 0.0, "type": "session_start"},
            {"t_sec": 1.0, "type": "audio", "bytes": _BYTES_PER_SEC},
        ],
    )

    self.assertFalse(rollout_io.has_transcript_source(rollout_dir))

  def test_returns_true_for_silent_wav_with_audio_only_events(self):
    rollout_dir = os.path.join(self.create_tempdir().full_path, "silent_events")
    _write_silent_wav(
        os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME), duration_s=1.0
    )
    _write_events(rollout_dir, [{"t_sec": 0.0, "type": "session_start"}])

    self.assertTrue(rollout_io.has_transcript_source(rollout_dir))

  def test_returns_false_for_corrupt_wav(self):
    rollout_dir = os.path.join(self.create_tempdir().full_path, "bad_wav")
    os.makedirs(rollout_dir)
    with open(
        os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME), "wb"
    ) as f:
      f.write(b"not a valid riff wav")

    self.assertFalse(rollout_io.has_transcript_source(rollout_dir))

  def test_full_duplex_rollout_requires_transcript_json_when_voiced(self):
    root = self.create_tempdir().full_path
    meta = {
        "format_version": 1,
        "tape_id": "fd",
        "client": {"client": "gemini_interactions", "full_duplex": True},
    }

    voiced_dir = os.path.join(root, "voiced")
    _write_voiced_wav(
        os.path.join(voiced_dir, schemas.OUTPUT_AUDIO_FILENAME), duration_s=2.0
    )
    _write_events(
        voiced_dir,
        [{"t_sec": 0.5, "type": "output_transcript", "text": "Hello"}],
    )
    test_utils.write_json(
        os.path.join(voiced_dir, schemas.ROLLOUT_FILENAME), meta
    )
    self.assertTrue(rollout_io.is_full_duplex_rollout(voiced_dir))
    self.assertFalse(rollout_io.has_transcript_source(voiced_dir))

    rollout_io.write_transcript(
        os.path.join(voiced_dir, schemas.TRANSCRIPT_FILENAME),
        schemas.Transcript(text="Hello", words=()),
    )
    self.assertTrue(rollout_io.has_transcript_source(voiced_dir))

    silent_dir = os.path.join(root, "silent")
    _write_silent_wav(
        os.path.join(silent_dir, schemas.OUTPUT_AUDIO_FILENAME), duration_s=1.0
    )
    test_utils.write_json(
        os.path.join(silent_dir, schemas.ROLLOUT_FILENAME), meta
    )
    self.assertTrue(rollout_io.has_transcript_source(silent_dir))


class LoadRolloutAndTimelineTest(absltest.TestCase):

  def _make_tape(self, tapes_dir: str) -> schemas.Tape:
    raw = test_utils.expectations()
    # Add a duplicate piece across expectations to verify deduplication, plus
    # explicit first_voiced_s / last_voiced_s to verify exclusive end step.
    raw["expectations"].append({
        "id": "dup_04",
        "scenario": "backchannel",
        "floor": "model_speaking",
        "pieces": [
            {
                "name": "carrier",
                "who": "user",
                "text": "Describe the rug.",
                "start_s": 1.0,
                "end_s": 3.0,
                "first_voiced_s": 1.0,
                "last_voiced_s": 3.0,
            },
            {
                "name": "bc",
                "who": "user",
                "text": "Uh-huh.",
                "start_s": 3.4,
                "end_s": 4.2,
                "first_voiced_s": 3.6,
                "last_voiced_s": 4.0,
            },
        ],
        "judge": "behavior",
        "question": "Continues talking through backchannel.",
        "hint": "Keeps talking.",
        "window": {"kind": "span", "from_s": 3.4, "to_s": 4.2},
    })
    tape_dir = test_utils.write_tape(tapes_dir, raw_expectations=raw)
    return dataset.load_tape_from_dir(tape_dir)

  def test_load_rollout_bins_words_boundary_steps_and_user_spans(self):
    root = self.create_tempdir().full_path
    tape = self._make_tape(os.path.join(root, "tapes"))
    rollout_dir = os.path.join(root, "rollouts", tape.tape_id)
    os.makedirs(rollout_dir)
    _write_silent_wav(
        os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME),
        duration_s=tape.duration_s + schemas.TAIL_S,
    )
    # Include t=0.0, t=0.6 (IEEE-754 0.6/0.2 = 2.9999999999999996 -> step 3),
    # two words inside step 3, and a tail word beyond duration_s + TAIL_S.
    tx = schemas.Transcript.from_words([
        schemas.Word(text="Start", start_s=0.0, end_s=0.15),
        schemas.Word(text="It", start_s=0.6, end_s=0.7),
        schemas.Word(text="is", start_s=0.72, end_s=0.79),
        schemas.Word(text="End", start_s=45.0, end_s=45.5),
    ])
    rollout_io.write_transcript(
        os.path.join(rollout_dir, schemas.TRANSCRIPT_FILENAME), tx
    )

    rollout = rollout_io.load_rollout(tape, rollout_dir, load_audio=True)

    expected_steps = schemas.to_step(tape.duration_s + schemas.TAIL_S)
    self.assertEqual(rollout.n_steps, expected_steps)
    self.assertLen(rollout.texts, expected_steps)
    self.assertEqual(rollout.texts[0], "Start")
    self.assertEqual(rollout.texts[3], "It is")
    self.assertEqual(rollout.texts[-1], "End")
    self.assertFalse(rollout.has_input_transcript)
    self.assertIsNotNone(rollout.model_audio)
    self.assertEqual(rollout.model_sample_rate, _SAMPLE_RATE)
    self.assertIsNotNone(rollout.user_audio)
    self.assertEqual(rollout.user_sample_rate, _SAMPLE_RATE)
    # Verify deduplication of "Describe the rug." [5, 15) and exclusive end
    # step (no +1) on [18, 20) ("Uh-huh." 3.6s..4.0s).
    self.assertIn(
        rollout_io.Segment(start_step=5, end_step=15, text="Describe the rug."),
        rollout.user_spans,
    )
    self.assertEqual(
        sum(1 for s in rollout.user_spans if s.text == "Describe the rug."), 1
    )
    self.assertIn(
        rollout_io.Segment(start_step=18, end_step=20, text="Uh-huh."),
        rollout.user_spans,
    )

  def test_load_rollout_preserves_cross_step_sentencepiece_heard_spans(self):
    root = self.create_tempdir().full_path
    tape = self._make_tape(os.path.join(root, "tapes"))
    rollout_dir = os.path.join(root, "rollouts", tape.tape_id)
    _write_events(
        rollout_dir,
        [
            {"t_sec": 1.15, "type": "input_transcript", "text": "Des"},
            {"t_sec": 1.25, "type": "input_transcript", "text": "cribe"},
            {"t_sec": 1.45, "type": "input_transcript", "text": " the"},
            {"t_sec": 1.65, "type": "input_transcript", "text": " rug."},
            {
                "t_sec": 2.0,
                "type": "audio",
                "play_at_s": 2.0,
                "bytes": _BYTES_PER_SEC,
            },
            {"t_sec": 2.1, "type": "output_transcript", "text": "Blue rug."},
            {"t_sec": 3.0, "type": "turn_complete"},
        ],
    )

    rollout = rollout_io.load_rollout(tape, rollout_dir, load_audio=False)

    self.assertIsNone(rollout.model_audio)
    self.assertEqual(rollout.model_sample_rate, 0)
    self.assertIsNone(rollout.user_audio)
    self.assertEqual(rollout.user_sample_rate, _SAMPLE_RATE)
    self.assertTrue(rollout.has_input_transcript)
    self.assertEqual(rollout.heard[5], "Des")
    self.assertEqual(rollout.heard[6], "cribe")
    self.assertEqual(
        rollout.heard_spans,
        (
            rollout_io.Segment(
                start_step=5, end_step=9, text="Describe the rug."
            ),
        ),
    )
    self.assertEqual(rollout.texts[10], "Blue")
    self.assertEqual(rollout.texts[12], "rug.")

  def test_format_span_formats_subminute_and_minute_boundaries(self):
    self.assertEqual(rollout_io.format_span(0, 5), "00:00.00-00:01.00")
    self.assertEqual(rollout_io.format_span(300, 305), "01:00.00-01:01.00")

  def test_render_timeline_prefers_user_spans_over_delayed_heard_spans(self):
    delayed_heard = dataclasses.replace(
        _sample_rollout(),
        heard_spans=(
            rollout_io.Segment(start_step=12, end_step=15, text="Heard user"),
        ),
    )

    rendered = rollout_io.render_timeline(
        delayed_heard, start_step=0, end_step=20
    )

    self.assertEqual(
        rendered,
        '[00:01.00-00:01.80] User: "Tape user"\n'
        '[00:01.00-00:02.00] Assistant: "Model reply"',
    )

  def test_render_timeline_falls_back_to_heard_spans_when_user_spans_empty(
      self,
  ):
    without_user_spans = dataclasses.replace(_sample_rollout(), user_spans=())

    rendered = rollout_io.render_timeline(
        without_user_spans, start_step=0, end_step=20
    )

    self.assertEqual(
        rendered,
        '[00:01.00-00:01.60] User: "Heard user"\n'
        '[00:01.00-00:02.00] Assistant: "Model reply"',
    )

  def test_render_timeline_omits_user_rows_without_user_or_heard_spans(self):
    without_any_user = dataclasses.replace(
        _sample_rollout(), user_spans=(), has_input_transcript=False
    )

    rendered = rollout_io.render_timeline(
        without_any_user, start_step=0, end_step=20
    )

    self.assertEqual(rendered, '[00:01.00-00:02.00] Assistant: "Model reply"')

  def test_render_timeline_model_per_step_emits_individual_steps(self):
    rendered = rollout_io.render_timeline(
        _sample_rollout(), start_step=0, end_step=20, model_per_step=True
    )

    self.assertEqual(
        rendered,
        '[00:01.00-00:01.80] User: "Tape user"\n'
        '[00:01.00-00:01.20] Assistant: "Model"\n'
        '[00:01.20-00:01.40] Assistant: "reply"',
    )

  def test_render_timeline_inserts_marks_before_rows_and_honors_start_in_span(
      self,
  ):
    rendered = rollout_io.render_timeline(
        _sample_rollout(),
        start_step=5,
        end_step=7,
        model_per_step=True,
        marks=[(5, "==== window open"), (7, "==== window close")],
        start_in_span=True,
    )
    self.assertEqual(
        rendered,
        "==== window open\n"
        '[00:01.00-00:01.80] User: "Tape user"\n'
        '[00:01.00-00:01.20] Assistant: "Model"\n'
        '[00:01.20-00:01.40] Assistant: "reply"\n'
        "==== window close",
    )

    # With start_in_span=True, a user span that began before start_step=6 is
    # omitted even though it overlaps [6, 10).
    trimmed = rollout_io.render_timeline(
        _sample_rollout(),
        start_step=6,
        end_step=10,
        model_per_step=True,
        start_in_span=True,
    )
    self.assertEqual(trimmed, '[00:01.20-00:01.40] Assistant: "reply"')


if __name__ == "__main__":
  absltest.main()
