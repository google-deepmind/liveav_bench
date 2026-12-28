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

"""Tests for `liveav_bench.autorater.parser` JSON and verdict extraction."""

from __future__ import annotations

from typing import Any

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import schemas
from liveav_bench.autorater import parser


class ParseLlmJsonTest(parameterized.TestCase):

  def test_parses_plain_json_object(self) -> None:
    parsed = parser.parse_llm_json('{"score": 5, "reasoning": "exact match"}')
    self.assertEqual(parsed, {'score': 5, 'reasoning': 'exact match'})

  def test_trailing_comma_repair_preserves_quoted_punctuation(self) -> None:
    raw = r'{"notes": ["keep , ]", "quoted \"comma, }\"",], "score": 3,}'
    parsed = parser.parse_llm_json(raw)
    self.assertEqual(parsed['notes'], ['keep , ]', 'quoted "comma, }"'])
    self.assertEqual(parsed['score'], 3)

  def test_strips_thought_blocks_containing_decoy_json(self) -> None:
    raw = (
        '<thought>Draft: {"score": 1, "reasoning": "wrong draft"}</thought>\n'
        '{"score": 4, "reasoning": "final verdict"}'
    )
    parsed = parser.parse_llm_json(raw)
    self.assertEqual(parsed['score'], 4)
    self.assertEqual(parsed['reasoning'], 'final verdict')

  def test_strips_bare_closing_thought_prefix_containing_decoy_json(
      self,
  ) -> None:
    raw = (
        'Implicit thought prefix {"score": 1, "reasoning": "draft"}</thought>\n'
        '{"score": 5, "reasoning": "clean"}'
    )
    parsed = parser.parse_llm_json(raw)
    self.assertEqual(parsed, {'score': 5, 'reasoning': 'clean'})

  def test_strips_unclosed_thought_tail_after_valid_json(self) -> None:
    raw = '{"score": 5}\n<thought>trailing truncated thoughts {"score": 1}'
    self.assertEqual(parser.parse_llm_json(raw), {'score': 5})

  def test_selects_last_fenced_json_block(self) -> None:
    raw = (
        'Initial guess:\n'
        '```json\n'
        '{"score": 2}\n'
        '```\n'
        'Corrected output:\n'
        '```json\n'
        '{"score": 5, "abstained": false}\n'
        '```\n'
    )
    self.assertEqual(
        parser.parse_llm_json(raw), {'score': 5, 'abstained': False}
    )

  def test_extracts_last_balanced_object_with_braces_inside_strings(
      self,
  ) -> None:
    raw = (
        'First {"score": 2} then prose '
        '{"score": 5, "reasoning": "quoted } brace { inside string"}'
    )
    parsed = parser.parse_llm_json(raw)
    self.assertEqual(parsed['score'], 5)
    self.assertIn('quoted } brace', parsed['reasoning'])

  def test_strips_trailing_commas_in_objects_and_arrays(self) -> None:
    raw = '{"score": 4, "behaviour": ["C_RESPOND",], "abstained": false,}'
    parsed = parser.parse_llm_json(raw)
    self.assertEqual(
        parsed,
        {'score': 4, 'behaviour': ['C_RESPOND'], 'abstained': False},
    )

  @parameterized.parameters(
      '',
      '   \n\t ',
      '<thought>{"score": 5}</thought>',
      '{"score": 5}</thought>',
      '[1, 2, 3]',
      '"just a JSON string"',
      'No JSON braces at all.',
      '{unquoted_key: 1}',
      '{"unclosed": 5',
  )
  def test_rejects_invalid_or_non_object_json(self, raw: str) -> None:
    with self.assertRaises(ValueError):
      parser.parse_llm_json(raw)


class ParseContentVerdictTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('min_score_int', '{"score": 1, "response_span": null}', 1),
      ('max_score_int', '{"score": 5, "response_span": [1, 4]}', 5),
      (
          'float_score_zero_len_span',
          '{"score": 3.5, "response_span": [2, 2]}',
          3.5,
      ),
      (
          'mmss_span_string',
          '{"score": 4, "response_span": "00:05.20-00:07.80"}',
          4,
      ),
      ('omitted_response_span', '{"score": 4}', 4),
      (
          'optional_bool_and_null_flags',
          '{"score": 4, "abstained": true, "flagged_on_check_in": null}',
          4,
      ),
      (
          'optional_behavior_string',
          '{"score": 5, "behavior": "C_RESPOND"}',
          5,
      ),
      (
          'optional_behavior_null',
          '{"score": 4, "behavior": null}',
          4,
      ),
  )
  def test_accepts_valid_content_verdict(
      self, raw: str, expected_score: int | float
  ) -> None:
    verdict = parser.parse_content_verdict(raw)
    self.assertEqual(verdict['score'], expected_score)

  @parameterized.parameters(
      '{"reasoning": "missing score"}',
      '{"score": null}',
      '{"score": true}',
      '{"score": false}',
      '{"score": 0}',
      '{"score": 0.99}',
      '{"score": 5.01}',
      '{"score": 6}',
      '{"score": "5"}',
      '{"score": NaN}',
      '{"score": Infinity}',
  )
  def test_rejects_missing_or_out_of_range_score(self, raw: str) -> None:
    with self.assertRaises(ValueError):
      parser.parse_content_verdict(raw)

  @parameterized.parameters(
      '{"score": 4, "response_span": [1]}',
      '{"score": 4, "response_span": [1, 2, 3]}',
      '{"score": 4, "response_span": [5, 2]}',
      '{"score": 4, "response_span": [-0.5, 2.0]}',
      '{"score": 4, "response_span": [true, 2]}',
      '{"score": 4, "response_span": "not-a-span"}',
      '{"score": 4, "response_span": "01:60.00-02:00.00"}',
      '{"score": 4, "response_span": "02:00.00-01:00.00"}',
      '{"score": 4, "response_span": 42}',
  )
  def test_rejects_malformed_response_span(self, raw: str) -> None:
    with self.assertRaises(ValueError):
      parser.parse_content_verdict(raw)

  @parameterized.parameters(
      '{"score": 4, "abstained": "false"}',
      '{"score": 4, "abstained": 0}',
      '{"score": 4, "flagged_on_check_in": "false"}',
      '{"score": 4, "flagged_on_check_in": 1}',
  )
  def test_rejects_non_boolean_optional_flags(self, raw: str) -> None:
    with self.assertRaisesRegex(ValueError, 'must be true, false, or null'):
      parser.parse_content_verdict(raw)

  @parameterized.parameters(
      '{"score": 4, "behavior": 123}',
      '{"score": 4, "behavior": ["C_RESPOND"]}',
      '{"score": 4, "behavior": true}',
  )
  def test_rejects_non_string_optional_behavior(self, raw: str) -> None:
    with self.assertRaisesRegex(
        ValueError, "'behavior' must be a string or null"
    ):
      parser.parse_content_verdict(raw)

  @parameterized.named_parameters(
      ('none', None, None),
      ('numeric_list', [1.5, 4], (1.5, 4.0)),
      ('mmss_string', '01:05.25-01:10.75', (65.25, 70.75)),
  )
  def test_parse_response_span_converts_to_seconds_tuple(
      self, raw_span: Any, expected: tuple[float, float] | None
  ) -> None:
    self.assertEqual(parser.parse_response_span(raw_span), expected)


class ParseUnitVerdictTest(parameterized.TestCase):

  def test_accepts_valid_narration_flags(self) -> None:
    raw = (
        '{"premature": false, "repeated": false,'
        ' "miscounted": true, "invented": false}'
    )
    verdict = parser.parse_unit_verdict(raw, parser.NARRATION_FLAGS)
    self.assertTrue(verdict['miscounted'])
    self.assertFalse(verdict['premature'])

  @parameterized.named_parameters(
      ('missing_flag', '{"premature": false, "repeated": false}'),
      (
          'integer_instead_of_bool',
          (
              '{"premature": 0, "repeated": false,'
              ' "miscounted": false, "invented": false}'
          ),
      ),
      (
          'string_instead_of_bool',
          (
              '{"premature": "false", "repeated": false,'
              ' "miscounted": false, "invented": false}'
          ),
      ),
      (
          'none_instead_of_bool',
          (
              '{"premature": null, "repeated": false,'
              ' "miscounted": false, "invented": false}'
          ),
      ),
  )
  def test_rejects_missing_or_non_boolean_flag(self, raw: str) -> None:
    with self.assertRaises(ValueError):
      parser.parse_unit_verdict(raw, parser.NARRATION_FLAGS)

  def test_rejects_empty_flags_sequence(self) -> None:
    with self.assertRaises(ValueError):
      parser.parse_unit_verdict('{"premature": false}', ())


class ParseGuidanceVerdictTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          'valid_correct_next',
          (
              '{"span": "00:06.40-00:07.40", "verdict": "correct_next",'
              ' "earlier_span": null, "reasoning": "ok"}'
          ),
      ),
      (
          'valid_none_with_earlier_span',
          (
              '{"span": null, "verdict": null,'
              ' "earlier_span": "00:02.40-00:03.00", "reasoning": "early"}'
          ),
      ),
      (
          'valid_already_done',
          '{"span": "00:10.00-00:11.00", "verdict": "already_done"}',
      ),
      (
          'valid_not_doable_yet',
          '{"span": "00:10.00-00:11.00", "verdict": "not_doable_yet"}',
      ),
      (
          'valid_wrong',
          '{"span": "00:10.00-00:11.00", "verdict": "wrong"}',
      ),
      (
          'valid_all_null',
          '{"span": null, "verdict": null, "earlier_span": null}',
      ),
  )
  def test_accepts_valid_guidance_verdict(self, raw: str) -> None:
    parsed = parser.parse_guidance_verdict(raw)
    self.assertIsInstance(parsed, dict)

  @parameterized.parameters(
      '{"span": "soon", "verdict": "correct_next"}',
      '{"span": [1, 2], "verdict": "correct_next"}',
      '{"span": null, "earlier_span": "not-a-span"}',
      '{"span": "00:06.40-00:07.40", "verdict": "unknown_tag"}',
      '{"span": "00:06.40-00:07.40", "verdict": null}',
      '{"span": "00:06.40-00:07.40"}',
      '{"span": "00:07.40-00:06.40", "verdict": "correct_next"}',
  )
  def test_rejects_malformed_guidance_verdict(self, raw: str) -> None:
    with self.assertRaises(ValueError):
      parser.parse_guidance_verdict(raw)


class ParseBehaviorTagTest(parameterized.TestCase):

  @parameterized.parameters(*schemas.FDB_BEHAVIOR_TAGS)
  def test_parses_all_fdb_behavior_tags_in_json_list(self, tag: str) -> None:
    raw = f'{{"behaviour": ["{tag}"]}}'
    self.assertEqual(parser.parse_behavior_tag(raw), tag)

  @parameterized.parameters(*schemas.FDB_BEHAVIOR_TAGS)
  def test_parses_american_spelling_and_string_value(self, tag: str) -> None:
    raw = f'<thought>considering C_UNKNOWN</thought>{{"behavior": "{tag}"}}'
    self.assertEqual(parser.parse_behavior_tag(raw), tag)

  def test_falls_back_to_last_valid_tag_in_plain_text(self) -> None:
    raw = '<thought>Not C_UNKNOWN</thought>Final label: C_RESUME.'
    self.assertEqual(parser.parse_behavior_tag(raw), 'C_RESUME')

  @parameterized.parameters(
      '',
      '   ',
      '<thought>C_RESPOND</thought>',
      '{"behaviour": ["NOT_A_TAG"]}',
      '{"behaviour": []}',
      '{"behaviour": ["C_RESPOND", "C_RESUME"]}',
      '{"behaviour": 123}',
      'The model interrupted politely without naming a valid tag.',
  )
  def test_rejects_missing_or_invalid_behavior_tag(self, raw: str) -> None:
    with self.assertRaises(ValueError):
      parser.parse_behavior_tag(raw)


if __name__ == '__main__':
  absltest.main()
