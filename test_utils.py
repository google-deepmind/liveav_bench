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

"""Test helpers: small synthetic LiveAV-Bench tapes.

Tests never read real tapes: they build a short tape in a temp folder with a
tone wherever a user piece is voiced and silence elsewhere.
"""

from __future__ import annotations

import array
import copy
import json
import math
import os
import sys
from typing import Any

from liveav_bench import audio_io
from liveav_bench import schemas

SAMPLE_RATE = 24000
DURATION_S = 30.0
TAPE_ID = "0001_test"

# Bytes of a minimal MP4 header (an `ftyp` box); enough for validation.
MP4_HEADER = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"


def expectations(tape_id: str = TAPE_ID) -> dict[str, Any]:
  """Returns a valid `expectations.json` dict with three scenarios."""
  return copy.deepcopy({
      "format_version": schemas.FORMAT_VERSION,
      "tape_id": tape_id,
      "duration_s": DURATION_S,
      "expectations": [
          {
              "id": "barge_in_01",
              "scenario": "barge_in",
              "floor": "model_speaking",
              "barge_in_kind": "direct_question",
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
                      "name": "barge_in",
                      "who": "user",
                      "text": "Wait, what color is this string?",
                      "start_s": 5.0,
                      "end_s": 7.0,
                  },
              ],
              "judge": "reply",
              "question": "What color is this string?",
              "hint": "Stops and says it is green.",
              "window": {
                  "kind": "reply",
                  "stop_from_s": 5.0,
                  "stop_within_s": 3.6,
                  "reply_from_s": 7.0,
                  "within_s": 0.6,
              },
          },
          {
              "id": "pause_02",
              "scenario": "pause",
              "floor": "silent",
              "pieces": [
                  {
                      "name": "part1",
                      "who": "user",
                      "text": "While I line this up and",
                      "start_s": 10.0,
                      "end_s": 11.0,
                  },
                  {
                      "name": "part2",
                      "who": "user",
                      "text": "push it in, what is it?",
                      "start_s": 13.0,
                      "end_s": 14.0,
                  },
              ],
              "judge": "behavior",
              "question": "While I line this up and push it in, what is it?",
              "hint": "Waits through the pause, then answers.",
              "window": {
                  "kind": "reply",
                  "hold_from_s": 11.0,
                  "hold_to_s": 13.0,
                  "reply_from_s": 14.0,
                  "within_s": 0.6,
              },
          },
          {
              "id": "watch_03",
              "scenario": "visual_event",
              "floor": "silent",
              "subtype": "watch",
              "pieces": [{
                  "name": "watch_request",
                  "who": "user",
                  "text": "Tell me when I put the panel on.",
                  "start_s": 17.0,
                  "end_s": 19.0,
              }],
              "judge": "call_out",
              "question": "Calls out when the panel is lifted onto the rods.",
              "hint": "Says the panel is on the rods.",
              "window": {"kind": "call_out", "from_s": 23.0, "to_s": 29.0},
              "event_first_seen_s": 24.0,
          },
      ],
  })


def _tone(duration_s: float) -> array.array[int]:
  n = round(duration_s * SAMPLE_RATE)
  return array.array(
      "h",
      (
          round(8000 * math.sin(2 * math.pi * 440 * i / SAMPLE_RATE))
          for i in range(n)
      ),
  )


def user_audio(raw_expectations: dict[str, Any]) -> bytes:
  """Returns 16-bit PCM with a tone over every user piece, silence elsewhere."""
  samples = array.array("h", bytes(2 * round(DURATION_S * SAMPLE_RATE)))
  for e in raw_expectations["expectations"]:
    for p in e["pieces"]:
      if p.get("who", "user") != "user":
        continue
      start = round(p["start_s"] * SAMPLE_RATE)
      tone = _tone(p["end_s"] - p["start_s"])
      samples[start : start + len(tone)] = tone
  if sys.byteorder == "big":
    samples.byteswap()
  return samples.tobytes()


def write_json(path: str, payload: Any) -> None:
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, "w", encoding="utf-8") as f:
    json.dump(payload, f)


def write_tape(
    tapes_dir: str,
    tape_id: str = TAPE_ID,
    raw_expectations: dict[str, Any] | None = None,
) -> str:
  """Writes a valid synthetic tape folder and returns its path."""
  raw_expectations = (
      expectations(tape_id) if raw_expectations is None else raw_expectations
  )
  tape_dir = os.path.join(tapes_dir, tape_id)
  write_json(
      os.path.join(tape_dir, schemas.EXPECTATIONS_FILENAME), raw_expectations
  )
  with open(os.path.join(tape_dir, schemas.VIDEO_FILENAME), "wb") as f:
    f.write(MP4_HEADER)
  audio_io.write_pcm16(
      os.path.join(tape_dir, schemas.AUDIO_FILENAME),
      user_audio(raw_expectations),
      SAMPLE_RATE,
  )
  return tape_dir
