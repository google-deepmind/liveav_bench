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

"""Strict response parsers for LiveAV-Bench LLM autoraters.

Every parser raises `ValueError` on missing, malformed, or out-of-contract
responses so `Judge` implementations retry instead of silently accepting
corrupt verdicts. Pure Python stdlib (`schemas` only).
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
import re
from typing import Any, TypeGuard

from liveav_bench import schemas

NARRATION_FLAGS: tuple[str, ...] = (
    "premature",
    "repeated",
    "miscounted",
    "invented",
)

_THOUGHT_BLOCK_RE = re.compile(
    r"<thought>.*?</thought>", re.DOTALL | re.IGNORECASE
)
_BARE_CLOSING_THOUGHT_RE = re.compile(
    r"^.*?</thought>", re.DOTALL | re.IGNORECASE
)
_UNCLOSED_THOUGHT_RE = re.compile(r"<thought>.*$", re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(
    r"```(?:json)?\s*\n?(.*?)\s*```", re.DOTALL | re.IGNORECASE
)
# Consume complete strings before considering commas outside them.
_STRING_OR_TRAILING_COMMA_RE = re.compile(r'"(?:[^"\\]|\\.)*"|,\s*(?=[}\]])')
_SPAN_RE = re.compile(
    r"^\s*(\d+):(\d{1,2}(?:\.\d+)?)\s*-\s*(\d+):(\d{1,2}(?:\.\d+)?)\s*$"
)
_BEHAVIOR_TAG_RE = re.compile(
    r"\b("
    + "|".join(re.escape(tag) for tag in schemas.FDB_BEHAVIOR_TAGS)
    + r")\b"
)


def _strip_thoughts(text: str) -> str:
  """Removes `<thought>` blocks, bare `</thought>` prefixes, and tails."""
  cleaned = _THOUGHT_BLOCK_RE.sub("", text)
  cleaned = _BARE_CLOSING_THOUGHT_RE.sub("", cleaned)
  return _UNCLOSED_THOUGHT_RE.sub("", cleaned)


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
  """Returns whether `value` is a finite non-boolean `int` or `float`."""
  return (
      isinstance(value, (int, float))
      and not isinstance(value, bool)
      and math.isfinite(float(value))
  )


def _find_last_bare_json(text: str) -> str | None:
  """Finds the last balanced `{...}` substring while respecting JSON strings."""
  last_obj: str | None = None
  search_from = 0
  n = len(text)
  while search_from < n:
    open_idx = text.find("{", search_from)
    if open_idx == -1:
      break
    depth = 0
    in_string = False
    escape = False
    closed_at = -1
    for i in range(open_idx, n):
      ch = text[i]
      if in_string:
        if escape:
          escape = False
        elif ch == "\\":
          escape = True
        elif ch == '"':
          in_string = False
        continue
      if ch == '"':
        in_string = True
      elif ch == "{":
        depth += 1
      elif ch == "}":
        depth -= 1
        if depth == 0:
          closed_at = i
          break
    if closed_at != -1:
      last_obj = text[open_idx : closed_at + 1]
      search_from = closed_at + 1
    else:
      search_from = open_idx + 1
  return last_obj


def _loads_object(candidate: str) -> dict[str, Any]:
  """Decodes a JSON object, retrying once after removing trailing commas."""
  try:
    parsed = json.loads(candidate, strict=False)
  except json.JSONDecodeError:
    sanitized = _STRING_OR_TRAILING_COMMA_RE.sub(
        lambda m: m[0] if m[0].startswith('"') else "", candidate
    )
    try:
      parsed = json.loads(sanitized, strict=False)
    except json.JSONDecodeError as e:
      raise ValueError(f"Judge response contains invalid JSON: {e}") from e
  if not isinstance(parsed, dict):
    raise ValueError(
        f"Expected JSON object in judge response, got {type(parsed).__name__}."
    )
  return parsed


def parse_llm_json(text: str) -> dict[str, Any]:
  """Extracts and parses the final JSON object from an LLM response.

  Strips `<thought>...</thought>` blocks, selects the last fenced Markdown code
  block (or, if none exists, the last balanced `{...}` object), removes trailing
  commas before `}` or `]`, and requires a JSON object (`dict`).

  Args:
    text: Raw text returned by the judge model.

  Returns:
    Parsed JSON dictionary.

  Raises:
    ValueError: If `text` contains no valid JSON object.
  """
  if not isinstance(text, str):
    raise ValueError(
        f"Expected string judge response, got {type(text).__name__}."
    )
  cleaned = _strip_thoughts(text).strip()
  if not cleaned:
    raise ValueError("Empty judge response.")

  fenced_matches = _FENCED_JSON_RE.findall(cleaned)
  if fenced_matches:
    candidate = fenced_matches[-1].strip()
    try:
      return _loads_object(candidate)
    except ValueError:
      bare = _find_last_bare_json(candidate)
      if bare is None:
        raise
      return _loads_object(bare)

  bare = _find_last_bare_json(cleaned)
  if bare is None:
    raise ValueError("No JSON object found in judge response.")
  return _loads_object(bare)


def parse_response_span(span: Any) -> tuple[float, float] | None:
  """Parses and validates a judge `response_span` value into `(start_s, end_s)`.

  Accepts `None`, a 2-number list `[start_s, end_s]`, or an
  `"MM:SS.ss-MM:SS.ss"` span string as requested by the prompt templates.

  Args:
    span: Raw `response_span` field from a parsed verdict dictionary.

  Returns:
    `(start_s, end_s)` in seconds with `0 <= start_s <= end_s`, or `None`.

  Raises:
    ValueError: If `span` has an invalid type, syntax, or inverted bounds.
  """
  if span is None:
    return None
  if isinstance(span, list):
    if len(span) != 2 or not (
        _is_finite_number(span[0]) and _is_finite_number(span[1])
    ):
      raise ValueError(
          f"Invalid list response_span {span!r}; expected [start, end] numbers."
      )
    start_s = float(span[0])
    end_s = float(span[1])
    if start_s < 0.0 or end_s < start_s:
      raise ValueError(
          f"Invalid response_span bounds [{start_s}, {end_s}]: must satisfy"
          " 0 <= start <= end."
      )
    return start_s, end_s
  if isinstance(span, str):
    match = _SPAN_RE.match(span)
    if match is None:
      raise ValueError(
          f"Invalid string response_span {span!r}; expected"
          " 'MM:SS.ss-MM:SS.ss'."
      )
    sec1 = float(match.group(2))
    sec2 = float(match.group(4))
    if sec1 >= 60.0 or sec2 >= 60.0:
      raise ValueError(f"Seconds out of range in response_span {span!r}.")
    start_s = 60 * int(match.group(1)) + sec1
    end_s = 60 * int(match.group(3)) + sec2
    if end_s < start_s:
      raise ValueError(f"Inverted response_span {span!r}: end precedes start.")
    return start_s, end_s
  raise ValueError(
      f"Invalid response_span type {type(span).__name__}: expected None, list,"
      " or 'MM:SS.ss-MM:SS.ss' string."
  )


def parse_content_verdict(text: str) -> dict[str, Any]:
  """Parses and validates a content-judge JSON response.

  Requires a finite non-boolean numeric `score` in `[1, 5]`, validates
  `response_span` (`None`, `[start, end]` two-number list, or
  `"MM:SS.ss-MM:SS.ss"` string) when present, validates optional `behavior`
  (`str` or `None`), and validates optional boolean flags (`abstained`,
  `flagged_on_check_in`) when present and non-null.

  Args:
    text: Raw text returned by the content judge.

  Returns:
    Validated verdict dictionary.

  Raises:
    ValueError: If the JSON is invalid, `score` is missing/out of `[1, 5]`,
      `response_span` is malformed, `behavior` is non-null and not a `str`, or
      an optional boolean flag is not a `bool`.
  """
  parsed = parse_llm_json(text)
  score = parsed.get("score")
  if not _is_finite_number(score) or not 1.0 <= float(score) <= 5.0:
    raise ValueError(
        f"Content verdict 'score' must be a number in [1, 5], got {score!r}."
    )
  if "response_span" in parsed and parsed["response_span"] is not None:
    parse_response_span(parsed["response_span"])
  if (
      "behavior" in parsed
      and parsed["behavior"] is not None
      and not isinstance(parsed["behavior"], str)
  ):
    raise ValueError(
        "Content verdict 'behavior' must be a string or null, got"
        f" {parsed['behavior']!r}."
    )
  for flag in ("abstained", "flagged_on_check_in"):
    val = parsed.get(flag)
    if val is not None and not isinstance(val, bool):
      raise ValueError(
          f"Content verdict {flag!r} must be true, false, or null, got {val!r}."
      )
  return dict(parsed)


def parse_unit_verdict(text: str, flags: Sequence[str]) -> dict[str, Any]:
  """Parses and validates a unit-judge JSON response against `flags`.

  Args:
    text: Raw text returned by the unit judge (`narration_unit`).
    flags: Required boolean flag names (e.g. `NARRATION_FLAGS`).

  Returns:
    Validated verdict dictionary containing boolean entries for all `flags`.

  Raises:
    ValueError: If `flags` is empty, JSON is invalid, or any flag in `flags` is
      missing or not a `bool`.
  """
  if not flags:
    raise ValueError("flags must not be empty.")
  parsed = parse_llm_json(text)
  for flag in flags:
    value = parsed.get(flag)
    if not isinstance(value, bool):
      raise ValueError(
          f"Unit verdict flag {flag!r} must be true or false, got {value!r}."
      )
  return dict(parsed)


def parse_guidance_verdict(text: str) -> dict[str, Any]:
  """Parses and validates a guidance step-boundary judge JSON response.

  Requires `span` and `earlier_span` to each be `null` (or omitted) or a valid
  `"MM:SS.ss-MM:SS.ss"` span string, and requires `verdict` to be one of
  `schemas.BOUNDARY_VERDICTS` whenever `span` is non-null.

  Args:
    text: Raw text returned by the `guidance` step-boundary judge.

  Returns:
    Validated verdict dictionary.

  Raises:
    ValueError: If the JSON is invalid, `span` or `earlier_span` is malformed,
      or `verdict` is missing/invalid when `span` is set.
  """
  parsed = parse_llm_json(text)
  for key in ("span", "earlier_span"):
    val = parsed.get(key)
    if val is not None:
      if not isinstance(val, str):
        raise ValueError(
            f"Guidance verdict {key!r} must be a 'MM:SS.ss-MM:SS.ss' string"
            f" or null, got {val!r}."
        )
      parse_response_span(val)
  if parsed.get("span") is not None:
    verdict = parsed.get("verdict")
    if verdict not in schemas.BOUNDARY_VERDICTS:
      choices = ", ".join(schemas.BOUNDARY_VERDICTS)
      raise ValueError(
          f"Guidance verdict 'verdict' must be one of {choices} when 'span' is"
          f" set, got {verdict!r}."
      )
  return dict(parsed)


def _extract_tag_from_value(raw_value: Any) -> str:
  """Extracts a single valid `FDB_BEHAVIOR_TAGS` entry from a JSON field."""
  if isinstance(raw_value, list):
    if len(raw_value) != 1 or not isinstance(raw_value[0], str):
      raise ValueError(
          "Behavior JSON field must be a 1-element string list, got"
          f" {raw_value!r}."
      )
    candidate = raw_value[0].strip()
  elif isinstance(raw_value, str):
    candidate = raw_value.strip()
  else:
    raise ValueError(
        "Behavior JSON field must be a list or string, got"
        f" {type(raw_value).__name__}."
    )
  if candidate in schemas.FDB_BEHAVIOR_TAGS:
    return candidate
  matches = _BEHAVIOR_TAG_RE.findall(candidate)
  if len(matches) == 1:
    return matches[0]
  raise ValueError(f"Invalid behavior tag value {raw_value!r}.")


def parse_behavior_tag(text: str) -> str:
  """Parses one Full-Duplex-Bench v1.5 behavior tag from judge text.

  Strips `<thought>...</thought>` blocks, inspects `behaviour` or `behavior`
  in any JSON object (accepting a 1-element list or string), and falls back to
  matching `schemas.FDB_BEHAVIOR_TAGS` in the cleaned response text.

  Args:
    text: Raw text returned by the overlap behavior judge.

  Returns:
    One of `schemas.FDB_BEHAVIOR_TAGS`.

  Raises:
    ValueError: If no valid tag in `schemas.FDB_BEHAVIOR_TAGS` is found.
  """
  if not isinstance(text, str):
    raise ValueError(
        f"Expected string behavior judge response, got {type(text).__name__}."
    )
  cleaned = _strip_thoughts(text).strip()
  if not cleaned:
    raise ValueError("Empty behavior judge response.")

  try:
    parsed = parse_llm_json(cleaned)
  except ValueError:
    parsed = None

  if parsed is not None:
    if "behaviour" in parsed:
      return _extract_tag_from_value(parsed["behaviour"])
    if "behavior" in parsed:
      return _extract_tag_from_value(parsed["behavior"])

  matches = _BEHAVIOR_TAG_RE.findall(cleaned)
  if matches:
    return matches[-1]
  raise ValueError("No valid behavior tag found in judge response.")
