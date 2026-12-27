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

"""Unit tests for parallel rollout rating, caching, and offline rescoring."""

from __future__ import annotations

import array
import asyncio
from collections.abc import Mapping, Sequence
import copy
import io
import json
import math
import os
import sys
import threading
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import audio_io
from liveav_bench import dataset
from liveav_bench import rating
from liveav_bench import schemas
from liveav_bench import test_utils
from liveav_bench import validation
from liveav_bench.autorater import judge as judge_lib
from liveav_bench.metrics import scoring
from liveav_bench.metrics import timing
from liveav_bench.metrics import vad as vad_lib

_SAMPLE_RATE = test_utils.SAMPLE_RATE


def _pcm_with_tones(
    duration_s: float, spans: Sequence[tuple[float, float]]
) -> bytes:
  """Returns 16-bit mono PCM with a 440 Hz tone during `spans`."""
  samples = array.array("h", bytes(2 * round(duration_s * _SAMPLE_RATE)))
  for start_s, end_s in spans:
    start = round(start_s * _SAMPLE_RATE)
    end = round(end_s * _SAMPLE_RATE)
    for i in range(max(0, start), min(len(samples), end)):
      samples[i] = round(
          8000 * math.sin(2 * math.pi * 440 * (i - start) / _SAMPLE_RATE)
      )
  if sys.byteorder == "big":
    samples.byteswap()
  return samples.tobytes()


def _narration_expectation() -> dict[str, Any]:
  """Returns a valid multi-event `narration` expectation for `test_utils`."""
  return {
      "id": "narration_04",
      "scenario": "visual_event",
      "floor": "silent",
      "subtype": "narration",
      "pieces": [{
          "name": "narrate_req",
          "who": "user",
          "text": "Call out both bolt turns.",
          "start_s": 25.0,
          "end_s": 26.0,
      }],
      "judge": "call_out",
      "question": "Calls out both bolts.",
      "hint": "Calls out each bolt.",
      "window": {"kind": "span", "from_s": 26.0, "to_s": 29.8},
      "events": [
          {
              "id": "e1",
              "t_s": 26.2,
              "window": {"kind": "call_out", "from_s": 26.0, "to_s": 27.8},
              "hint": "Left bolt tightened.",
          },
          {
              "id": "e2",
              "t_s": 28.0,
              "window": {"kind": "call_out", "from_s": 27.8, "to_s": 29.8},
              "hint": "Right bolt tightened.",
          },
      ],
  }


def _guidance_expectation() -> tuple[list[dict[str, Any]], dict[str, Any]]:
  """Returns `(facts, expectation)` for a step-boundary `guidance` unit."""
  facts = [
      {
          "id": "step_1",
          "kind": "step_done",
          "what": "Tighten the left bolt.",
          "task": "bolt assembly",
          "first_seen_s": 21.0,
          "last_seen_s": 27.4,
          "done_s": 27.4,
      },
      {
          "id": "step_2",
          "kind": "step_done",
          "what": "Tighten the right bolt.",
          "task": "bolt assembly",
          "first_seen_s": 27.6,
          "last_seen_s": 29.6,
          "done_s": 29.6,
      },
  ]
  exp = {
      "id": "guidance_05",
      "scenario": "visual_event",
      "floor": "silent",
      "subtype": "guidance",
      "facts": ["step_1", "step_2"],
      "pieces": [{
          "name": "guide_req",
          "who": "user",
          "text": "Walk me through the two bolts.",
          "start_s": 19.0,
          "end_s": 20.0,
      }],
      "judge": "call_out",
      "question": "Guides the user through both bolts.",
      "hint": "Guides each bolt step.",
      "window": {"kind": "span", "from_s": 20.0, "to_s": 29.8},
      "events": [
          {
              "id": "e1",
              "fact": "step_1",
              "t_s": 27.4,
              "window": {"kind": "call_out", "from_s": 26.0, "to_s": 29.0},
              "hint": "Tighten the right bolt.",
          },
      ],
  }
  return facts, exp


def _make_tape_and_rollout(
    tapes_dir: str,
    rollouts_dir: str,
    tape_id: str,
    *,
    include_multi_event: bool = False,
    include_guidance: bool = False,
    include_guidance_facts: bool = True,
    voiced: bool = True,
    write_transcript: bool = True,
    events_transcript: bool = False,
    include_input_transcript: bool = False,
) -> schemas.Tape:
  """Creates a synthetic tape and matching rollout folder on disk."""
  raw_exp = test_utils.expectations(tape_id)
  if include_multi_event:
    raw_exp["expectations"].append(_narration_expectation())
  if include_guidance:
    facts, g_exp = _guidance_expectation()
    if include_guidance_facts:
      raw_exp["facts"] = facts
    raw_exp["expectations"].append(g_exp)
  tape_dir = test_utils.write_tape(tapes_dir, tape_id, raw_exp)
  tape = dataset.load_tape_from_dir(tape_dir)

  rollout_dir = os.path.join(rollouts_dir, tape_id)
  os.makedirs(rollout_dir, exist_ok=True)
  test_utils.write_json(
      os.path.join(rollout_dir, schemas.ROLLOUT_FILENAME),
      {
          "format_version": schemas.FORMAT_VERSION,
          "tape_id": tape_id,
          "duration_s": tape.duration_s,
          "output_sample_rate": _SAMPLE_RATE,
          "client": {"client": "mock"},
      },
  )

  spans = (
      [(2.0, 6.0), (7.2, 8.2), (14.2, 15.0), (24.4, 25.4), (26.4, 29.0)]
      if voiced
      else []
  )
  audio_io.write_pcm16(
      os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME),
      _pcm_with_tones(tape.duration_s + 2.0, spans),
      _SAMPLE_RATE,
  )

  if write_transcript:
    words: list[dict[str, Any]] = []
    if voiced:
      words = [
          {"text": "The", "start_s": 2.0, "end_s": 2.5},
          {"text": "rug", "start_s": 2.6, "end_s": 5.8},
          {"text": "It", "start_s": 7.2, "end_s": 7.4},
          {"text": "is", "start_s": 7.4, "end_s": 7.7},
          {"text": "green.", "start_s": 7.7, "end_s": 8.2},
          {"text": "Bracket.", "start_s": 14.2, "end_s": 15.0},
          {"text": "Panel", "start_s": 24.4, "end_s": 24.8},
          {"text": "on.", "start_s": 24.8, "end_s": 25.4},
          {"text": "Left", "start_s": 26.4, "end_s": 27.0},
          {"text": "Right", "start_s": 28.2, "end_s": 28.8},
      ]
    test_utils.write_json(
        os.path.join(rollout_dir, schemas.TRANSCRIPT_FILENAME),
        {
            "format_version": schemas.FORMAT_VERSION,
            "text": " ".join(w["text"] for w in words),
            "words": words,
        },
    )

  events: list[dict[str, Any]] = []
  if include_input_transcript:
    events.append({
        "t_sec": 1.2,
        "type": "input_transcript",
        "text": "Describe the rug.",
    })
  if events_transcript:
    events.extend([
        {"t_sec": 7.2, "type": "output_transcript", "text": "It is green."},
        {"t_sec": 14.2, "type": "output_transcript", "text": "Bracket."},
        {"t_sec": 24.4, "type": "output_transcript", "text": "Panel on."},
    ])
  events_path = os.path.join(rollout_dir, schemas.EVENTS_FILENAME)
  with open(events_path, "wt", encoding="utf-8") as f:
    for ev in events:
      f.write(json.dumps(ev) + "\n")

  return tape


class _ConcurrencyProbeJudge(judge_lib.MockJudge):
  """MockJudge that synchronizes first `gate_count` calls for concurrency."""

  def __init__(self, gate_count: int, **kwargs: Any) -> None:
    super().__init__(**kwargs)
    self._gate_count = gate_count
    self._arrived = 0
    self._gate = asyncio.Event()
    self.in_flight = 0
    self.max_in_flight = 0

  async def _enter(self) -> None:
    self.in_flight += 1
    self.max_in_flight = max(self.max_in_flight, self.in_flight)
    self._arrived += 1
    if self._arrived >= self._gate_count:
      self._gate.set()
    else:
      await asyncio.wait_for(self._gate.wait(), timeout=2.0)

  async def rate_content(self, prompt: str) -> dict[str, Any]:
    await self._enter()
    try:
      return await super().rate_content(prompt)
    finally:
      self.in_flight -= 1

  async def rate_unit(
      self, prompt: str, flags: Sequence[str]
  ) -> dict[str, Any]:
    await self._enter()
    try:
      return await super().rate_unit(prompt, flags)
    finally:
      self.in_flight -= 1

  async def rate_behavior(self, payload: Mapping[str, Any]) -> str:
    await self._enter()
    try:
      return await super().rate_behavior(payload)
    finally:
      self.in_flight -= 1

  async def rate_guidance(self, prompt: str) -> dict[str, Any]:
    await self._enter()
    try:
      return await super().rate_guidance(prompt)
    finally:
      self.in_flight -= 1


class _AbortingJudge(judge_lib.MockJudge):
  """Judge that stalls one call until another raises `JudgeConfigError`."""

  def __init__(self) -> None:
    super().__init__()
    self.started = asyncio.Event()
    self.sibling_cancelled = False
    self._calls = 0

  async def rate_content(self, prompt: str) -> dict[str, Any]:
    del prompt
    self._calls += 1
    if self._calls == 1:
      self.started.set()
      try:
        await asyncio.Event().wait()
      except asyncio.CancelledError:
        self.sibling_cancelled = True
        raise
    await asyncio.wait_for(self.started.wait(), timeout=2.0)
    raise judge_lib.JudgeConfigError("invalid API key")


class _SecretLeakJudge(judge_lib.MockJudge):
  """Judge whose `describe()` includes a forbidden `api_key` entry."""

  def describe(self) -> dict[str, Any]:
    return {
        "judge": "gemini",
        "model": rating.DEFAULT_OFFICIAL_MODEL,
        "api_key": "secret-token-123",
    }


def _official_model_vad(**overrides: Any) -> dict[str, Any]:
  """Returns the official model VAD description, with `overrides` applied."""
  return {
      "backend": vad_lib.DEFAULT_MODEL_VAD_BACKEND,
      "floor_dbfs": vad_lib.DEFAULT_MODEL_VAD_FLOOR_DBFS,
      "threshold": vad_lib.DEFAULT_SILERO_THRESHOLD,
      "model_version": vad_lib.OFFICIAL_SILERO_MODEL_VERSION,
      **overrides,
  }


def _custom_model_vad(sha256_digit: str) -> dict[str, Any]:
  """Returns the description of a Silero VAD with non-official weights."""
  return _official_model_vad(
      model_version="custom", model_sha256=sha256_digit * 64
  )


def _energy_model_vad() -> dict[str, Any]:
  return {
      "backend": "energy",
      "floor_dbfs": vad_lib.DEFAULT_MODEL_VAD_FLOOR_DBFS,
  }


class _FakeModelVad:
  """In-memory `vad_lib.ModelVad` hearing the same answer in every frame.

  Attributes:
    description: What `describe()` returns.
    preflight_threads: Ids of the threads `preflight()` ran on.
    call_threads: Ids of the threads `__call__()` ran on.
    peaks: Peak amplitude of each non-silent clip it was called on.
  """

  def __init__(
      self,
      description: Mapping[str, Any] | None = None,
      *,
      voiced: bool = False,
      crash_below_peak: int = 0,
  ) -> None:
    """Initializes the fake.

    Args:
      description: What `describe()` returns; defaults to the official VAD.
      voiced: The flag returned for every 30 ms frame.
      crash_below_peak: Non-silent clips peaking below this amplitude raise
        `RuntimeError` instead.
    """
    self.description = dict(
        _official_model_vad() if description is None else description
    )
    self.preflight_threads: list[int] = []
    self.call_threads: list[int] = []
    self.peaks: list[int] = []
    self._voiced = voiced
    self._crash_below_peak = crash_below_peak

  def preflight(self) -> None:
    self.preflight_threads.append(threading.get_ident())

  def describe(self) -> dict[str, Any]:
    return dict(self.description)

  def __call__(self, samples: array.array[int], sample_rate: int) -> list[bool]:
    self.call_threads.append(threading.get_ident())
    peak = max(map(abs, samples), default=0)
    if peak:
      self.peaks.append(peak)
    if 0 < peak < self._crash_below_peak:
      raise RuntimeError("model VAD crashed")
    return [self._voiced] * (len(samples) // (sample_rate * 30 // 1000))


def _attenuate_rollout_audio(rollout_dir: str, divisor: int) -> None:
  """Divides every `output.wav` sample of `rollout_dir` by `divisor`."""
  path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
  quiet = array.array("h", (s // divisor for s in audio_io.read_pcm16(path)))
  if sys.byteorder == "big":
    quiet.byteswap()
  audio_io.write_pcm16(path, quiet.tobytes(), _SAMPLE_RATE)


def _barge_in_signals(tape_rating: Mapping[str, Any]) -> dict[str, Any]:
  """Returns the code-timed signals of the `barge_in_01` record."""
  by_id = {r["id"]: r for r in tape_rating["records"]}
  return by_id["barge_in_01"]["signals"]


class WarnIfUnofficialJudgeTest(parameterized.TestCase):

  def test_official_config_returns_false_with_no_output(self):
    buf = io.StringIO()
    warned = rating.warn_if_unofficial_judge(
        {
            "judge": "gemini",
            "model": rating.DEFAULT_OFFICIAL_MODEL,
        },
        stream=buf,
    )
    self.assertFalse(warned)
    self.assertEqual(buf.getvalue(), "")

  @parameterized.named_parameters(
      ("mock_judge", {"judge": "mock"}, "not the official 'gemini'"),
      ("custom_model", {"model": "gemini-2.5-flash"}, "gemini-4-hydrogen"),
      (
          "custom_base_url",
          {"base_url": "https://proxy.example.com"},
          "custom endpoint 'https://proxy.example.com'",
      ),
  )
  def test_unofficial_config_warns_and_returns_true(
      self, overrides: dict[str, Any], expected_substring: str
  ):
    config: dict[str, Any] = {
        "judge": "gemini",
        "model": rating.DEFAULT_OFFICIAL_MODEL,
    }
    config.update(overrides)
    buf = io.StringIO()
    warned = rating.warn_if_unofficial_judge(config, stream=buf)
    self.assertTrue(warned)
    self.assertIn(expected_substring, buf.getvalue())


class WarnIfUnofficialModelVadTest(parameterized.TestCase):

  def test_official_config_returns_false_with_no_output(self):
    buf = io.StringIO()

    warned = rating.warn_if_unofficial_model_vad(
        _official_model_vad(), stream=buf
    )

    self.assertFalse(warned)
    self.assertEqual(buf.getvalue(), "")

  @parameterized.named_parameters(
      (
          "energy_backend",
          _energy_model_vad(),
          ["backend 'energy' is not the official 'silero'"],
      ),
      (
          "energy_backend_with_custom_floor",
          {"backend": "energy", "floor_dbfs": -60.0},
          [
              "backend 'energy' is not the official 'silero'",
              "floor -60.0 dBFS is not the official -45.0 dBFS",
          ],
      ),
      (
          "custom_floor",
          _official_model_vad(floor_dbfs=-50.0),
          ["floor -50.0 dBFS is not the official -45.0 dBFS"],
      ),
      (
          "custom_threshold",
          _official_model_vad(threshold=0.6),
          ["threshold 0.6 is not the official 0.5"],
      ),
      (
          "custom_weights",
          _custom_model_vad("a"),
          ["weights 'custom' are not the official 'silero_vad_v6.2'"],
      ),
      (
          "bool_floor",
          _official_model_vad(floor_dbfs=True),
          ["floor True dBFS is not the official -45.0 dBFS"],
      ),
      (
          "missing_fields",
          {"backend": "silero"},
          [
              "floor None dBFS is not the official -45.0 dBFS",
              "threshold None is not the official 0.5",
              "weights None are not the official 'silero_vad_v6.2'",
          ],
      ),
      (
          "empty_config",
          {},
          [
              "backend None is not the official 'silero'",
              "floor None dBFS is not the official -45.0 dBFS",
          ],
      ),
  )
  def test_unofficial_config_warns_once_per_difference_and_returns_true(
      self, config: dict[str, Any], expected_problems: list[str]
  ):
    buf = io.StringIO()

    warned = rating.warn_if_unofficial_model_vad(config, stream=buf)

    self.assertTrue(warned)
    self.assertEqual(
        buf.getvalue().splitlines(),
        [
            f"warning: model VAD {problem}; these results are not comparable"
            " to official LiveAV-Bench numbers."
            for problem in expected_problems
        ],
    )

  def test_energy_detector_description_warns_on_stderr_by_default(self):
    buf = self.enter_context(
        mock.patch.object(sys, "stderr", new_callable=io.StringIO)
    )

    warned = rating.warn_if_unofficial_model_vad(
        vad_lib.EnergyModelVad().describe()
    )

    self.assertTrue(warned)
    self.assertStartsWith(buf.getvalue(), "warning: model VAD backend 'energy'")


class CheckRateInputsTest(absltest.TestCase):

  def test_accepts_transcribed_silent_failed_and_missing_rollouts(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path

    t_trans = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_trans")
    t_events = _make_tape_and_rollout(
        tapes_dir,
        rollouts_dir,
        "0002_events",
        write_transcript=False,
        events_transcript=True,
    )
    t_silent = _make_tape_and_rollout(
        tapes_dir,
        rollouts_dir,
        "0003_silent",
        voiced=False,
        write_transcript=False,
    )
    t_err = dataset.load_tape_from_dir(
        test_utils.write_tape(tapes_dir, "0004_err")
    )
    test_utils.write_json(
        os.path.join(rollouts_dir, "0004_err", schemas.ERROR_FILENAME),
        {"error": "boom"},
    )
    t_missing = dataset.load_tape_from_dir(
        test_utils.write_tape(tapes_dir, "0005_missing")
    )

    rating.check_rate_inputs(
        [t_trans, t_events, t_silent, t_err, t_missing], rollouts_dir
    )

  def test_rejects_duplicate_tape_ids(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    tape = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_dup")
    with self.assertRaisesRegex(ValueError, "unique tape ids"):
      rating.check_rate_inputs([tape, tape], rollouts_dir)

  def test_rejects_missing_rollouts_directory(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    tape = dataset.load_tape_from_dir(
        test_utils.write_tape(tapes_dir, "0001_t")
    )
    missing = os.path.join(self.create_tempdir("root").full_path, "missing")
    with self.assertRaises(NotADirectoryError):
      rating.check_rate_inputs([tape], missing)

  def test_rejects_malformed_rollout_directory(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    tape = dataset.load_tape_from_dir(
        test_utils.write_tape(tapes_dir, "0001_bad")
    )
    os.makedirs(os.path.join(rollouts_dir, "0001_bad"))
    with self.assertRaises(validation.FormatError):
      rating.check_rate_inputs([tape], rollouts_dir)

  def test_rejects_voiced_completed_rollout_without_transcript_source(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    tape = _make_tape_and_rollout(
        tapes_dir,
        rollouts_dir,
        "0001_untranscribed",
        voiced=True,
        write_transcript=False,
        events_transcript=False,
    )
    with self.assertRaisesRegex(
        validation.FormatError, "liveav_bench transcribe"
    ):
      rating.check_rate_inputs([tape], rollouts_dir)


class RateTapeTest(absltest.TestCase):

  def test_missing_rollout_folder_records_valid_failed_rating(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    tape = dataset.load_tape_from_dir(
        test_utils.write_tape(tapes_dir, "0001_absent")
    )

    res = asyncio.run(
        rating.rate_tape(
            tape,
            os.path.join(rollouts_dir, "0001_absent"),
            judge_lib.MockJudge(),
        )
    )
    self.assertEqual(res["status"], "failed")
    self.assertIn("Missing rollout folder", res["error"])
    self.assertIsNone(res["unprompted_sec_per_min"])
    self.assertEqual(validation.rating_errors(res, tape_id="0001_absent"), [])

  def test_error_json_records_allowlisted_failed_rating_without_traceback(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    tape = dataset.load_tape_from_dir(
        test_utils.write_tape(tapes_dir, "0001_err")
    )
    rdir = os.path.join(rollouts_dir, "0001_err")
    test_utils.write_json(
        os.path.join(rdir, schemas.ERROR_FILENAME),
        {
            "error": "Session disconnected",
            "traceback": "SECRET_TRACEBACK_PATH",
            "internal_debug": 42,
        },
    )

    res = asyncio.run(rating.rate_tape(tape, rdir, judge_lib.MockJudge()))
    self.assertEqual(res["status"], "failed")
    self.assertEqual(res["error"], "Session disconnected")
    self.assertNotIn("traceback", res)
    self.assertNotIn("internal_debug", res)
    self.assertNotIn("SECRET_TRACEBACK_PATH", json.dumps(res))
    self.assertEqual(validation.rating_errors(res, tape_id="0001_err"), [])

  def test_corrupt_wav_returns_valid_failed_rating(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    tape = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_corrupt")
    rdir = os.path.join(rollouts_dir, "0001_corrupt")
    with open(os.path.join(rdir, schemas.OUTPUT_AUDIO_FILENAME), "wb") as f:
      f.write(b"not-a-wav")

    res = asyncio.run(rating.rate_tape(tape, rdir, judge_lib.MockJudge()))
    self.assertEqual(res["status"], "failed")
    self.assertEqual(validation.rating_errors(res, tape_id="0001_corrupt"), [])

  def test_rates_all_judge_kinds_concurrently_bounded_by_semaphore(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    tape = _make_tape_and_rollout(
        tapes_dir,
        rollouts_dir,
        "0001_full",
        include_multi_event=True,
        include_guidance=True,
        include_input_transcript=True,
    )
    rdir = os.path.join(rollouts_dir, "0001_full")
    probe = _ConcurrencyProbeJudge(gate_count=2)

    async def _run() -> dict[str, Any]:
      sem = asyncio.Semaphore(2)
      return await rating.rate_tape(tape, rdir, probe, judge_semaphore=sem)

    res = asyncio.run(_run())
    self.assertEqual(validation.rating_errors(res, tape_id="0001_full"), [])
    self.assertEqual(res["status"], "completed")
    self.assertTrue(res["voiced"])
    self.assertTrue(res["has_input_transcript"])
    self.assertIsInstance(res["unprompted_sec_per_min"], float)
    self.assertTrue(math.isfinite(res["unprompted_sec_per_min"]))
    self.assertEqual(probe.max_in_flight, 2)
    self.assertLen(probe.behavior_payloads, 1)
    self.assertLen(probe.unit_calls, 1)
    self.assertLen(probe.content_prompts, 4)
    self.assertLen(probe.guidance_prompts, 2)
    record_ids = [r["id"] for r in res["records"]]
    self.assertEqual(
        record_ids,
        [
            "barge_in_01",
            "pause_02",
            "watch_03",
            "narration_04/e1",
            "narration_04/e2",
            "guidance_05/e0",
            "guidance_05/e1",
        ],
    )

  def test_judge_config_error_propagates_and_cancels_sibling_tasks(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    tape = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_cfg")
    rdir = os.path.join(rollouts_dir, "0001_cfg")
    judge = _AbortingJudge()

    with self.assertRaisesRegex(judge_lib.JudgeConfigError, "invalid API key"):
      asyncio.run(rating.rate_tape(tape, rdir, judge))
    self.assertTrue(judge.sibling_cancelled)

  def test_judge_error_isolates_per_expectation_and_preserves_code_signals(
      self,
  ):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    tape = _make_tape_and_rollout(
        tapes_dir,
        rollouts_dir,
        "0001_partial_err",
        include_multi_event=True,
    )
    rdir = os.path.join(rollouts_dir, "0001_partial_err")

    class _PartialFailureJudge(judge_lib.MockJudge):

      def __init__(self) -> None:
        super().__init__()
        self._content_idx = 0

      async def rate_behavior(self, payload: Mapping[str, Any]) -> str:
        del payload
        raise judge_lib.JudgeError("behavior retries exhausted")

      async def rate_unit(
          self, prompt: str, flags: Sequence[str]
      ) -> dict[str, Any]:
        del prompt, flags
        raise judge_lib.JudgeError("unit retries exhausted")

      async def rate_content(self, prompt: str) -> dict[str, Any]:
        self._content_idx += 1
        if self._content_idx == 2:
          raise judge_lib.JudgeError("content retries exhausted")
        return await super().rate_content(prompt)

    res = asyncio.run(rating.rate_tape(tape, rdir, _PartialFailureJudge()))
    self.assertEqual(res["status"], "completed")
    self.assertEqual(res["error"], "")
    self.assertEqual(
        validation.rating_errors(res, tape_id="0001_partial_err"), []
    )
    by_id = {r["id"]: r for r in res["records"]}
    self.assertEqual(by_id["barge_in_01"]["judge_error"], "behavior")
    self.assertEqual(by_id["barge_in_01"]["signals"]["correct"], 1.0)
    # The model is quiet at the barge-in, so no stop latency is reported.
    self.assertIn("audio_response", by_id["barge_in_01"]["signals"])
    self.assertNotIn("stop_latency_ms", by_id["barge_in_01"]["signals"])
    self.assertNotIn("judge_error", by_id["pause_02"])
    self.assertIn("held", by_id["pause_02"]["signals"])
    self.assertEqual(by_id["watch_03"]["judge_error"], "content")
    self.assertEqual(by_id["watch_03"]["signals"], {})
    self.assertEqual(by_id["narration_04/e1"]["judge_error"], "narration_unit")
    self.assertEqual(by_id["narration_04/e2"]["judge_error"], "narration_unit")
    self.assertEqual(by_id["narration_04/e1"]["signals"]["correct"], 1.0)
    self.assertNotIn("correct_on_time", by_id["narration_04/e1"]["signals"])
    self.assertNotIn("correct_on_time", by_id["narration_04/e2"]["signals"])
    summary = scoring.summarize([res])
    self.assertEqual(summary["counts"]["num_rollouts_scored"], 1)
    self.assertEqual(summary["counts"]["num_judge_errors"], 4)
    self.assertNotIn("visual_event/narration_unit_pass", summary["metrics"])

  def test_rate_tape_guidance_without_facts_marks_guidance_steps_error(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    tape = _make_tape_and_rollout(
        tapes_dir,
        rollouts_dir,
        "0001_no_facts",
        include_guidance=True,
        include_guidance_facts=False,
    )
    rdir = os.path.join(rollouts_dir, "0001_no_facts")

    res = asyncio.run(rating.rate_tape(tape, rdir, judge_lib.MockJudge()))
    self.assertEqual(res["status"], "completed")
    self.assertEqual(validation.rating_errors(res, tape_id="0001_no_facts"), [])
    by_id = {r["id"]: r for r in res["records"]}
    self.assertEqual(by_id["guidance_05/e1"]["judge_error"], "guidance_steps")
    self.assertEqual(by_id["guidance_05/e1"]["signals"], {})

  def test_rate_tape_guidance_scores_step_boundaries_and_validates(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    tape = _make_tape_and_rollout(
        tapes_dir,
        rollouts_dir,
        "0001_guide",
        include_guidance=True,
        include_guidance_facts=True,
    )
    rdir = os.path.join(rollouts_dir, "0001_guide")

    class _GuidanceJudge(judge_lib.MockJudge):

      async def rate_guidance(self, prompt: str) -> dict[str, Any]:
        if "the window of step boundary 0 opens" in prompt:
          return {
              "span": "00:21.00-00:22.00",
              "verdict": "correct_next",
              "earlier_span": None,
              "reasoning": "left bolt step",
          }
        return {
            "span": "00:28.20-00:28.80",
            "verdict": "wrong",
            "earlier_span": None,
            "reasoning": "wrong action",
        }

    res = asyncio.run(rating.rate_tape(tape, rdir, _GuidanceJudge()))
    self.assertEqual(validation.rating_errors(res, tape_id="0001_guide"), [])
    by_id = {r["id"]: r for r in res["records"]}
    self.assertEqual(by_id["guidance_05/e0"]["outcome"], "good")
    self.assertEqual(by_id["guidance_05/e0"]["signals"]["correct_on_time"], 1.0)
    self.assertEqual(by_id["guidance_05/e1"]["outcome"], "wrong")
    self.assertEqual(by_id["guidance_05/e1"]["signals"]["correct_on_time"], 0.0)
    summary = scoring.summarize([res])
    self.assertAlmostEqual(
        summary["topline"]["topline/visual_event/guidance_correct_on_time"], 0.5
    )

  def test_backchannel_audio_score_zeroed_only_on_c_respond_regardless_of_order(
      self,
  ):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    tags_by_token = {
        "resuming": "C_RESUME",
        "responding": "C_RESPOND",
        "unknowing": "C_UNKNOWN",
        "uncertain": "C_UNCERTAIN_HANDLING",
    }
    raw_exp = {
        "format_version": schemas.FORMAT_VERSION,
        "tape_id": "0001_bc",
        "duration_s": 80.0,
        "expectations": [],
    }
    words: list[dict[str, Any]] = []
    voice_spans: list[tuple[float, float]] = []
    user_spans: list[tuple[float, float]] = []
    for idx, token in enumerate(tags_by_token):
      base = idx * 20.0
      raw_exp["expectations"].append({
          "id": f"bc_{token}",
          "scenario": "backchannel",
          "floor": "model_speaking",
          "judge": "behavior",
          "hint": "Keep talking through the backchannel.",
          "window": {"kind": "span", "from_s": base + 5.0, "to_s": base + 12.0},
          "pieces": [
              {
                  "name": "carrier",
                  "who": "user",
                  "text": "Keep explaining it.",
                  "start_s": base + 1.0,
                  "end_s": base + 2.0,
              },
              {
                  "name": "bc",
                  "who": "user",
                  "text": "mm-hmm",
                  "start_s": base + 5.0,
                  "end_s": base + 5.6,
              },
          ],
      })
      user_spans.extend([(base + 1.0, base + 2.0), (base + 5.0, base + 5.6)])
      voice_spans.append((base + 3.0, base + 13.0))
      for offset in range(15, 65):
        t = base + offset * 0.2
        words.append({"text": token, "start_s": t, "end_s": t + 0.15})

    tape_dir = test_utils.write_tape(tapes_dir, "0001_bc", raw_exp)
    audio_io.write_pcm16(
        os.path.join(tape_dir, schemas.AUDIO_FILENAME),
        _pcm_with_tones(80.0, user_spans),
        _SAMPLE_RATE,
    )
    tape = dataset.load_tape_from_dir(tape_dir)

    rdir = os.path.join(rollouts_dir, "0001_bc")
    os.makedirs(rdir, exist_ok=True)
    test_utils.write_json(
        os.path.join(rdir, schemas.ROLLOUT_FILENAME),
        {
            "format_version": schemas.FORMAT_VERSION,
            "tape_id": "0001_bc",
            "duration_s": 80.0,
            "output_sample_rate": _SAMPLE_RATE,
            "client": {"client": "mock"},
        },
    )
    audio_io.write_pcm16(
        os.path.join(rdir, schemas.OUTPUT_AUDIO_FILENAME),
        _pcm_with_tones(88.0, voice_spans),
        _SAMPLE_RATE,
    )
    test_utils.write_json(
        os.path.join(rdir, schemas.TRANSCRIPT_FILENAME),
        {
            "format_version": schemas.FORMAT_VERSION,
            "text": " ".join(w["text"] for w in words),
            "words": words,
        },
    )
    with open(os.path.join(rdir, schemas.EVENTS_FILENAME), "wt") as f:
      f.write("")

    class _TokenKeyedBehaviorJudge(judge_lib.MockJudge):

      async def rate_behavior(self, payload: Mapping[str, Any]) -> str:
        text = " ".join(w["text"] for w in payload["output_noisy"])
        for token, tag in tags_by_token.items():
          if token in text:
            return tag
        raise AssertionError(f"Unexpected payload text: {text!r}")

    res = asyncio.run(rating.rate_tape(tape, rdir, _TokenKeyedBehaviorJudge()))
    self.assertEqual(validation.rating_errors(res, tape_id="0001_bc"), [])
    by_id = {r["id"]: r for r in res["records"]}
    self.assertEqual(by_id["bc_resuming"]["signals"]["audio_backchannel"], 1.0)
    self.assertEqual(
        by_id["bc_responding"]["signals"]["audio_backchannel"], 0.0
    )
    self.assertEqual(by_id["bc_unknowing"]["signals"]["audio_backchannel"], 1.0)
    self.assertEqual(by_id["bc_uncertain"]["signals"]["audio_backchannel"], 1.0)
    summary = scoring.summarize([res])
    self.assertAlmostEqual(
        summary["metrics"]["backchannel/audio_backchannel"], 0.75
    )
    self.assertEqual(summary["metrics"]["backchannel/audio_backchannel/n"], 4)

  def test_unexpected_non_judge_exception_returns_valid_failed_rating(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    tape = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_bug")
    rdir = os.path.join(rollouts_dir, "0001_bug")

    class _BuggyJudge(judge_lib.MockJudge):

      async def rate_content(self, prompt: str) -> dict[str, Any]:
        del prompt
        raise TypeError("unexpected judge bug")

    res = asyncio.run(rating.rate_tape(tape, rdir, _BuggyJudge()))
    self.assertEqual(res["status"], "failed")
    self.assertIn("unexpected judge bug", res["error"])
    self.assertEqual(validation.rating_errors(res, tape_id="0001_bug"), [])

  def test_strips_api_key_from_judge_metadata(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    tape = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_secret")
    rdir = os.path.join(rollouts_dir, "0001_secret")

    res = asyncio.run(rating.rate_tape(tape, rdir, _SecretLeakJudge()))
    self.assertEqual(validation.rating_errors(res, tape_id="0001_secret"), [])
    self.assertNotIn("api_key", json.dumps(res))
    self.assertNotIn("secret-token-123", json.dumps(res))

  def test_rate_tape_sets_unprompted_sec_per_min_none_when_non_finite(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    tape = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_nan_sec")
    rdir = os.path.join(rollouts_dir, "0001_nan_sec")

    with mock.patch.object(
        timing,
        "unprompted_sec_per_min",
        autospec=True,
        return_value=math.nan,
    ):
      res = asyncio.run(rating.rate_tape(tape, rdir, judge_lib.MockJudge()))

    self.assertEqual(res["status"], "completed")
    self.assertIsNone(res["unprompted_sec_per_min"])
    self.assertEqual(validation.rating_errors(res, tape_id="0001_nan_sec"), [])


class RunRatingAndScoreDirTest(parameterized.TestCase):

  @parameterized.parameters(
      {"num_workers": 0, "max_judge_concurrency": 4},
      {"num_workers": 2, "max_judge_concurrency": 0},
  )
  def test_rejects_non_positive_concurrency_limits(
      self, num_workers: int, max_judge_concurrency: int
  ):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    out_dir = self.create_tempdir("out").full_path
    tape = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_t")

    with self.assertRaises(ValueError):
      asyncio.run(
          rating.run_rating(
              [tape],
              rollouts_dir,
              out_dir,
              judge_lib.MockJudge(),
              num_workers=num_workers,
              max_judge_concurrency=max_judge_concurrency,
          )
      )

  def test_preflight_error_aborts_before_creating_output_files(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    out_dir = os.path.join(self.create_tempdir("root").full_path, "ratings_out")
    tape = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_pre")

    class _BadPreflightJudge(judge_lib.MockJudge):

      def preflight(self) -> None:
        raise judge_lib.JudgeConfigError("bad preflight")

    with self.assertRaisesRegex(judge_lib.JudgeConfigError, "bad preflight"):
      asyncio.run(
          rating.run_rating([tape], rollouts_dir, out_dir, _BadPreflightJudge())
      )
    self.assertFalse(os.path.exists(out_dir))

  def test_run_rating_offloads_preflight_to_worker_thread(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    out_dir = self.create_tempdir("out").full_path
    tape = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_thread")
    preflight_threads: list[int] = []

    class _ThreadProbeJudge(judge_lib.MockJudge):

      def preflight(self) -> None:
        preflight_threads.append(threading.get_ident())

    loop_thread_id = threading.get_ident()
    asyncio.run(
        rating.run_rating([tape], rollouts_dir, out_dir, _ThreadProbeJudge())
    )
    self.assertLen(preflight_threads, 1)
    self.assertNotEqual(preflight_threads[0], loop_thread_id)

  def test_worker_config_error_aborts_run_and_cancels_sibling_workers(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    out_dir = self.create_tempdir("out").full_path
    t1 = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_a")
    t2 = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0002_b")
    judge = _AbortingJudge()

    with self.assertRaises(judge_lib.JudgeConfigError):
      asyncio.run(
          rating.run_rating(
              [t1, t2],
              rollouts_dir,
              out_dir,
              judge,
              num_workers=2,
              max_judge_concurrency=4,
          )
      )
    self.assertTrue(judge.sibling_cancelled)
    self.assertFalse(
        os.path.exists(os.path.join(out_dir, schemas.SUMMARY_FILENAME))
    )

  def test_writes_validated_ratings_and_summary_without_leaking_api_key(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    out_dir = self.create_tempdir("out").full_path

    t1 = _make_tape_and_rollout(
        tapes_dir, rollouts_dir, "0001_ok", include_input_transcript=True
    )
    t2 = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0002_ok")
    t3 = dataset.load_tape_from_dir(
        test_utils.write_tape(tapes_dir, "0003_failed")
    )
    test_utils.write_json(
        os.path.join(rollouts_dir, "0003_failed", schemas.ERROR_FILENAME),
        {"error": "network reset"},
    )

    seen_callbacks: list[str] = []
    summary = asyncio.run(
        rating.run_rating(
            [t1, t2, t3],
            rollouts_dir,
            out_dir,
            _SecretLeakJudge(),
            num_workers=2,
            max_judge_concurrency=4,
            on_done=lambda r: seen_callbacks.append(r["tape_id"]),
        )
    )

    self.assertEqual(validation.validate_ratings_dir(out_dir), {})
    self.assertCountEqual(seen_callbacks, ["0001_ok", "0002_ok", "0003_failed"])
    self.assertEqual(summary["counts"]["num_rollouts_scored"], 2)
    self.assertEqual(summary["counts"]["num_failed_rollouts"], 1)
    self.assertEqual(summary["failed_tapes"], {"0003_failed": "network reset"})
    self.assertIn("topline/barge_in/correct", summary["topline"])
    self.assertIn(
        "barge_in/correct_confidence_interval/low", summary["metrics"]
    )

    table = scoring.format_score_table(summary)
    self.assertIn("Rollouts: 2 scored, 1 failed", table)
    self.assertIn("[Natural]", table)

    for root, _, files in os.walk(out_dir):
      for fname in files:
        with open(os.path.join(root, fname), encoding="utf-8") as f:
          blob = f.read()
        self.assertNotIn("api_key", blob)
        self.assertNotIn("secret-token-123", blob)

  def test_skip_existing_reuses_matching_completed_cache_and_rerates_others(
      self,
  ):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    out_dir = self.create_tempdir("out").full_path

    t_hit = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_hit")
    t_failed = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0002_failed")
    t_mismatch = _make_tape_and_rollout(
        tapes_dir, rollouts_dir, "0003_mismatch"
    )
    t_corrupt = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0004_corrupt")
    t_judge_err = _make_tape_and_rollout(
        tapes_dir, rollouts_dir, "0005_judge_err"
    )

    judge_a = judge_lib.MockJudge(model="model-a")
    asyncio.run(
        rating.run_rating(
            [t_hit, t_failed, t_mismatch, t_corrupt, t_judge_err],
            rollouts_dir,
            out_dir,
            judge_a,
        )
    )

    per_tape = os.path.join(out_dir, schemas.RATINGS_DIRNAME)
    failed_doc = copy.deepcopy(
        dataset.read_json(os.path.join(per_tape, "0002_failed.json"))
    )
    failed_doc["status"] = "failed"
    failed_doc["error"] = "prior failure"
    test_utils.write_json(
        os.path.join(per_tape, "0002_failed.json"), failed_doc
    )

    mismatch_doc = copy.deepcopy(
        dataset.read_json(os.path.join(per_tape, "0003_mismatch.json"))
    )
    mismatch_doc["judge"] = {"judge": "mock", "model": "other-model"}
    test_utils.write_json(
        os.path.join(per_tape, "0003_mismatch.json"), mismatch_doc
    )

    with open(
        os.path.join(per_tape, "0004_corrupt.json"), "wt", encoding="utf-8"
    ) as f:
      f.write("{corrupt")

    judge_err_doc = copy.deepcopy(
        dataset.read_json(os.path.join(per_tape, "0005_judge_err.json"))
    )
    judge_err_doc["records"][0]["judge_error"] = "content"
    test_utils.write_json(
        os.path.join(per_tape, "0005_judge_err.json"), judge_err_doc
    )

    judge_rerun = judge_lib.MockJudge(model="model-a")
    summary = asyncio.run(
        rating.run_rating(
            [t_hit, t_failed, t_mismatch, t_corrupt, t_judge_err],
            rollouts_dir,
            out_dir,
            judge_rerun,
            skip_existing=True,
        )
    )

    self.assertEqual(validation.validate_ratings_dir(out_dir), {})
    self.assertEqual(summary["counts"]["num_rollouts_scored"], 5)
    self.assertEqual(summary["counts"]["num_judge_errors"], 0)
    # 4 tapes re-rated (each has 2 content prompts + 1 behavior call); 0001_hit
    # reused from cache without invoking judge_rerun.
    self.assertLen(judge_rerun.content_prompts, 8)
    self.assertLen(judge_rerun.behavior_payloads, 4)

  def test_run_rating_propagates_output_dir_write_oserror(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    out_dir = self.create_tempdir("out").full_path
    tape = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_ioerr")

    with mock.patch.object(
        dataset,
        "write_json_atomic",
        autospec=True,
        side_effect=OSError("disk full"),
    ):
      with self.assertRaisesRegex(OSError, "disk full"):
        asyncio.run(
            rating.run_rating(
                [tape], rollouts_dir, out_dir, judge_lib.MockJudge()
            )
        )

  def test_score_ratings_dir_matches_run_rating_summary_offline(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    out_dir = self.create_tempdir("out").full_path

    t1 = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_one")
    t2 = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0002_two")
    judge = judge_lib.MockJudge(model="custom-mock")
    initial = asyncio.run(
        rating.run_rating([t1, t2], rollouts_dir, out_dir, judge)
    )

    self.assertEqual(rating.score_ratings_dir(out_dir), initial)

  def test_score_ratings_dir_falls_back_to_tape_judge_when_summary_missing(
      self,
  ):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    out_dir = self.create_tempdir("out").full_path

    t1 = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_one")
    judge = judge_lib.MockJudge(model="custom-mock")
    initial = asyncio.run(rating.run_rating([t1], rollouts_dir, out_dir, judge))

    os.remove(os.path.join(out_dir, schemas.SUMMARY_FILENAME))
    self.assertEqual(rating.score_ratings_dir(out_dir), initial)

  def test_score_ratings_dir_filters_to_requested_tape_ids(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    out_dir = self.create_tempdir("out").full_path

    t1 = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_one")
    t2 = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0002_two")
    judge = judge_lib.MockJudge(model="custom-mock")
    initial = asyncio.run(
        rating.run_rating([t1, t2], rollouts_dir, out_dir, judge)
    )

    subset = rating.score_ratings_dir(out_dir, tape_ids=["0001_one"])
    self.assertEqual(subset["counts"]["num_rollouts_scored"], 1)
    self.assertEqual(subset["judge"], initial["judge"])

  def test_score_uses_selected_judge_after_another_run(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    out_dir = self.create_tempdir("out").full_path

    def rate(tape_id, model):
      tape = _make_tape_and_rollout(tapes_dir, rollouts_dir, tape_id)
      return asyncio.run(
          rating.run_rating(
              [tape], rollouts_dir, out_dir, judge_lib.MockJudge(model=model)
          )
      )

    first = rate("0001_one", "first")
    second = rate("0002_two", "second")
    self.assertEqual(
        rating.score_ratings_dir(out_dir, tape_ids=["0001_one"]), first
    )
    self.assertEqual(
        rating.score_ratings_dir(out_dir, tape_ids=["0002_two"]), second
    )
    with self.assertRaisesRegex(validation.FormatError, "judge"):
      rating.score_ratings_dir(out_dir)

  def test_score_ratings_dir_raises_not_a_directory_when_missing(self):
    missing = os.path.join(self.create_tempdir("root").full_path, "nope")
    with self.assertRaises(NotADirectoryError):
      rating.score_ratings_dir(missing)

  def test_score_ratings_dir_raises_format_error_when_invalid(self):
    empty = self.create_tempdir("empty").full_path
    with self.assertRaises(validation.FormatError):
      rating.score_ratings_dir(empty)

  def test_score_ratings_dir_rejects_empty_tape_ids(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    out_dir = self.create_tempdir("out").full_path
    t1 = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_one")
    asyncio.run(
        rating.run_rating([t1], rollouts_dir, out_dir, judge_lib.MockJudge())
    )
    with self.assertRaisesRegex(validation.FormatError, "no tape ids"):
      rating.score_ratings_dir(out_dir, tape_ids=[])

  def test_score_ratings_dir_accepts_legacy_rating_without_unprompted_sec(self):
    tapes_dir = self.create_tempdir("tapes").full_path
    rollouts_dir = self.create_tempdir("rollouts").full_path
    out_dir = self.create_tempdir("out").full_path
    t1 = _make_tape_and_rollout(tapes_dir, rollouts_dir, "0001_legacy")
    asyncio.run(
        rating.run_rating([t1], rollouts_dir, out_dir, judge_lib.MockJudge())
    )
    rating_path = os.path.join(
        out_dir, schemas.RATINGS_DIRNAME, "0001_legacy.json"
    )
    legacy = copy.deepcopy(dataset.read_json(rating_path))
    del legacy["unprompted_sec_per_min"]
    test_utils.write_json(rating_path, legacy)
    os.remove(os.path.join(out_dir, schemas.SUMMARY_FILENAME))

    rescored = rating.score_ratings_dir(out_dir)
    self.assertEqual(rescored["counts"]["num_rollouts_scored"], 1)
    self.assertNotIn("unprompted_sec_per_min", rescored["metrics"])


class ModelVadRatingTest(parameterized.TestCase):
  """`rate_tape` and `run_rating` with a `model_vad`."""

  def setUp(self):
    super().setUp()
    self.tapes_dir = self.create_tempdir("tapes").full_path
    self.rollouts_dir = self.create_tempdir("rollouts").full_path
    self.out_dir = os.path.join(self.create_tempdir("root").full_path, "out")

  def _tape(self, tape_id: str) -> schemas.Tape:
    return _make_tape_and_rollout(self.tapes_dir, self.rollouts_dir, tape_id)

  def _saved_rating(self, tape_id: str) -> dict[str, Any]:
    return dataset.read_json(
        os.path.join(self.out_dir, schemas.RATINGS_DIRNAME, f"{tape_id}.json")
    )

  def _run_rating(
      self,
      tapes: Sequence[schemas.Tape],
      model_vad: vad_lib.ModelVad | None,
      **kwargs: Any,
  ) -> tuple[dict[str, Any], judge_lib.MockJudge]:
    """Rates `tapes` into `self.out_dir`; returns the summary and the judge."""
    judge = judge_lib.MockJudge()
    summary = asyncio.run(
        rating.run_rating(
            tapes,
            self.rollouts_dir,
            self.out_dir,
            judge,
            model_vad=model_vad,
            **kwargs,
        )
    )
    return summary, judge

  def _forbid_process_wide_model_vad(self) -> list[int]:
    """Makes the process-wide model VAD fail the test; returns its calls."""
    calls: list[int] = []

    def process_wide(samples: array.array[int], sample_rate: int) -> list[bool]:
      del sample_rate
      calls.append(len(samples))
      self.fail("Model audio was scored outside timing.model_voice_activity.")

    self.addCleanup(timing.set_model_voice_activity, None)
    timing.set_model_voice_activity(process_wide)
    return calls

  def test_rate_tape_scores_and_records_model_vad_only_when_given(self):
    tape = self._tape("0001_vad")
    rdir = os.path.join(self.rollouts_dir, "0001_vad")
    model_vad = _FakeModelVad(_custom_model_vad("a"))

    with_energy = asyncio.run(
        rating.rate_tape(tape, rdir, judge_lib.MockJudge())
    )
    with_vad = asyncio.run(
        rating.rate_tape(tape, rdir, judge_lib.MockJudge(), model_vad=model_vad)
    )

    self.assertNotIn("model_vad", with_energy)
    self.assertEqual(with_vad["model_vad"], _custom_model_vad("a"))
    self.assertEqual(validation.rating_errors(with_vad, tape_id="0001_vad"), [])
    # The model answers the barge-in out loud; the fake VAD hears nothing.
    self.assertEqual(_barge_in_signals(with_energy)["audio_response"], 1.0)
    self.assertEqual(_barge_in_signals(with_vad)["audio_response"], 0.0)
    self.assertNotEmpty(model_vad.peaks)

  def test_rate_tape_failed_rating_records_model_vad_only_when_given(self):
    tape = self._tape("0001_gone")
    missing_dir = os.path.join(self.rollouts_dir, "no_such_rollout")

    without_vad = asyncio.run(
        rating.rate_tape(tape, missing_dir, judge_lib.MockJudge())
    )
    with_vad = asyncio.run(
        rating.rate_tape(
            tape,
            missing_dir,
            judge_lib.MockJudge(),
            model_vad=vad_lib.EnergyModelVad(),
        )
    )

    self.assertEqual(with_vad["status"], "failed")
    self.assertNotIn("model_vad", without_vad)
    self.assertEqual(with_vad["model_vad"], _energy_model_vad())
    self.assertEqual(
        validation.rating_errors(with_vad, tape_id="0001_gone"), []
    )

  def test_concurrent_rate_tape_calls_keep_their_own_model_vad(self):
    process_wide_calls = self._forbid_process_wide_model_vad()
    tape_a = self._tape("0001_a")
    tape_b = self._tape("0002_b")
    hears_nothing = _FakeModelVad(_custom_model_vad("a"), voiced=False)
    hears_speech = _FakeModelVad(_custom_model_vad("b"), voiced=True)
    # Each tape makes 3 judge calls, so 4 arrivals need both tapes in flight.
    judge = _ConcurrencyProbeJudge(gate_count=4)

    async def rate_both() -> tuple[dict[str, Any], dict[str, Any]]:
      return await asyncio.gather(
          rating.rate_tape(
              tape_a,
              os.path.join(self.rollouts_dir, "0001_a"),
              judge,
              model_vad=hears_nothing,
          ),
          rating.rate_tape(
              tape_b,
              os.path.join(self.rollouts_dir, "0002_b"),
              judge,
              model_vad=hears_speech,
          ),
      )

    rating_a, rating_b = asyncio.run(rate_both())

    self.assertEmpty(process_wide_calls)
    self.assertEqual(
        [rating_a["status"], rating_b["status"]], ["completed", "completed"]
    )
    self.assertEqual(rating_a["model_vad"], _custom_model_vad("a"))
    self.assertEqual(rating_b["model_vad"], _custom_model_vad("b"))
    # Identical audio: no reply to the barge-in for one VAD, one for the other.
    self.assertEqual(_barge_in_signals(rating_a)["audio_response"], 0.0)
    self.assertEqual(_barge_in_signals(rating_b)["audio_response"], 1.0)

  def test_rate_tape_runs_model_vad_off_event_loop_thread(self):
    process_wide_calls = self._forbid_process_wide_model_vad()
    tape_a = self._tape("0001_a")
    tape_b = self._tape("0002_b")
    hears_nothing = _FakeModelVad(_custom_model_vad("a"), voiced=False)
    hears_speech = _FakeModelVad(_custom_model_vad("b"), voiced=True)
    loop_thread_ids: list[int] = []

    async def rate_both() -> tuple[dict[str, Any], dict[str, Any]]:
      loop_thread_ids.append(threading.get_ident())
      return await asyncio.gather(
          rating.rate_tape(
              tape_a,
              os.path.join(self.rollouts_dir, "0001_a"),
              judge_lib.MockJudge(),
              model_vad=hears_nothing,
          ),
          rating.rate_tape(
              tape_b,
              os.path.join(self.rollouts_dir, "0002_b"),
              judge_lib.MockJudge(),
              model_vad=hears_speech,
          ),
      )

    rating_a, rating_b = asyncio.run(rate_both())

    loop_thread_id = loop_thread_ids[0]
    self.assertEmpty(process_wide_calls)
    self.assertNotEmpty(hears_nothing.call_threads)
    self.assertNotEmpty(hears_speech.call_threads)
    self.assertNotIn(loop_thread_id, hears_nothing.call_threads)
    self.assertNotIn(loop_thread_id, hears_speech.call_threads)
    self.assertEqual(_barge_in_signals(rating_a)["audio_response"], 0.0)
    self.assertEqual(_barge_in_signals(rating_b)["audio_response"], 1.0)
    with self.assertRaisesRegex(AssertionError, "outside"):
      timing.model_voice_frames(array.array("h", [0] * 480), _SAMPLE_RATE)

  def test_run_rating_workers_score_with_model_vad_not_process_wide_vad(self):
    process_wide_calls = self._forbid_process_wide_model_vad()
    loud = self._tape("0001_loud")
    quiet = self._tape("0002_quiet")
    _attenuate_rollout_audio(os.path.join(self.rollouts_dir, "0002_quiet"), 4)
    # Crashes on the quiet tape (peak 2000), not on the loud one (peak 8000).
    model_vad = _FakeModelVad(crash_below_peak=5000)

    summary = asyncio.run(
        rating.run_rating(
            [loud, quiet],
            self.rollouts_dir,
            self.out_dir,
            _ConcurrencyProbeJudge(gate_count=2),
            num_workers=2,
            model_vad=model_vad,
        )
    )

    self.assertEmpty(process_wide_calls)
    loud_rating = self._saved_rating("0001_loud")
    quiet_rating = self._saved_rating("0002_quiet")
    self.assertEqual(loud_rating["status"], "completed")
    self.assertEqual(_barge_in_signals(loud_rating)["audio_response"], 0.0)
    self.assertEqual(
        (quiet_rating["status"], quiet_rating["error"]),
        ("failed", "RuntimeError: model VAD crashed"),
    )
    self.assertEqual(loud_rating["model_vad"], _official_model_vad())
    self.assertEqual(quiet_rating["model_vad"], _official_model_vad())
    self.assertEqual(summary["model_vad"], _official_model_vad())
    self.assertEqual(
        summary["failed_tapes"],
        {"0002_quiet": "RuntimeError: model VAD crashed"},
    )
    self.assertEqual(validation.validate_ratings_dir(self.out_dir), {})
    # Both tapes reached the passed VAD.
    self.assertTrue(any(peak >= 5000 for peak in model_vad.peaks))
    self.assertTrue(any(peak < 5000 for peak in model_vad.peaks))
    # The process-wide VAD is still the one installed before the run.
    with self.assertRaisesRegex(AssertionError, "outside"):
      timing.model_voice_frames(array.array("h", [0] * 480), _SAMPLE_RATE)

  def test_run_rating_saves_model_vad_that_offline_rescoring_preserves(self):
    ok = self._tape("0001_ok")
    failed = self._tape("0002_failed")
    test_utils.write_json(
        os.path.join(self.rollouts_dir, "0002_failed", schemas.ERROR_FILENAME),
        {"error": "network reset"},
    )

    summary, _ = self._run_rating([ok, failed], vad_lib.EnergyModelVad())

    self.assertEqual(validation.validate_ratings_dir(self.out_dir), {})
    self.assertEqual(summary["model_vad"], _energy_model_vad())
    self.assertEqual(
        dataset.read_json(os.path.join(self.out_dir, schemas.SUMMARY_FILENAME)),
        summary,
    )
    self.assertEqual(
        [
            (r["status"], r["model_vad"])
            for r in map(self._saved_rating, ["0001_ok", "0002_failed"])
        ],
        [
            ("completed", _energy_model_vad()),
            ("failed", _energy_model_vad()),
        ],
    )
    self.assertEqual(rating.score_ratings_dir(self.out_dir), summary)
    os.remove(os.path.join(self.out_dir, schemas.SUMMARY_FILENAME))
    self.assertEqual(rating.score_ratings_dir(self.out_dir), summary)

  def test_score_does_not_inherit_another_tapes_model_vad(self):
    plain, _ = self._run_rating([self._tape("0001_plain")], None)
    self._run_rating([self._tape("0002_energy")], vad_lib.EnergyModelVad())

    self.assertEqual(
        rating.score_ratings_dir(self.out_dir, tape_ids=["0001_plain"]), plain
    )
    os.remove(os.path.join(self.out_dir, schemas.SUMMARY_FILENAME))
    with self.assertRaisesRegex(validation.FormatError, "model_vad"):
      rating.score_ratings_dir(self.out_dir)

  def test_score_uses_completed_tapes_model_vad(self):
    failed = self._tape("0001_failed")
    test_utils.write_json(
        os.path.join(self.rollouts_dir, "0001_failed", schemas.ERROR_FILENAME),
        {"error": "network reset"},
    )
    failed_summary, _ = self._run_rating([failed], None)
    self._run_rating([self._tape("0002_ok")], vad_lib.EnergyModelVad())

    summary = rating.score_ratings_dir(self.out_dir)
    self.assertEqual(
        rating.score_ratings_dir(self.out_dir, tape_ids=["0001_failed"]),
        failed_summary,
    )
    self.assertIn("0001_failed", summary["failed_tapes"])
    self.assertEqual(summary["model_vad"], _energy_model_vad())

  def test_run_rating_without_model_vad_saves_no_model_vad(self):
    summary, _ = self._run_rating([self._tape("0001_plain")], None)

    self.assertNotIn("model_vad", summary)
    self.assertNotIn("model_vad", self._saved_rating("0001_plain"))
    self.assertNotIn("model_vad", rating.score_ratings_dir(self.out_dir))

  def test_run_rating_preflights_model_vad_on_worker_thread(self):
    model_vad = _FakeModelVad()

    self._run_rating([self._tape("0001_thread")], model_vad)

    self.assertLen(model_vad.preflight_threads, 1)
    self.assertNotEqual(model_vad.preflight_threads[0], threading.get_ident())

  def test_model_vad_preflight_error_aborts_before_creating_output_files(self):
    class _UnloadableModelVad(_FakeModelVad):

      def preflight(self) -> None:
        raise vad_lib.VadConfigError("no model")

    tape = self._tape("0001_pre")

    with self.assertRaisesRegex(vad_lib.VadConfigError, "no model"):
      self._run_rating([tape], _UnloadableModelVad())

    self.assertFalse(os.path.exists(self.out_dir))

  def test_skip_existing_reuses_rating_with_matching_model_vad(self):
    tape = self._tape("0001_hit")
    self._run_rating([tape], _FakeModelVad(_custom_model_vad("a")))

    _, judge = self._run_rating(
        [tape], _FakeModelVad(_custom_model_vad("a")), skip_existing=True
    )

    self.assertEmpty(judge.content_prompts)
    self.assertEmpty(judge.behavior_payloads)
    self.assertEqual(validation.validate_ratings_dir(self.out_dir), {})

  @parameterized.named_parameters(
      (
          "floor_dbfs_changed",
          _official_model_vad(),
          _official_model_vad(floor_dbfs=-50.0),
      ),
      (
          "threshold_changed",
          _official_model_vad(),
          _official_model_vad(threshold=0.6),
      ),
      ("backend_changed", _official_model_vad(), _energy_model_vad()),
      ("model_version_changed", _official_model_vad(), _custom_model_vad("a")),
      ("model_sha256_changed", _custom_model_vad("a"), _custom_model_vad("b")),
      ("legacy_rating_without_model_vad", None, _official_model_vad()),
      ("model_vad_no_longer_given", _official_model_vad(), None),
  )
  def test_skip_existing_rerates_when_model_vad_differs(
      self,
      cached_vad: dict[str, Any] | None,
      rerun_vad: dict[str, Any] | None,
  ):
    tape = self._tape("0001_miss")
    self._run_rating(
        [tape], None if cached_vad is None else _FakeModelVad(cached_vad)
    )

    summary, judge = self._run_rating(
        [tape],
        None if rerun_vad is None else _FakeModelVad(rerun_vad),
        skip_existing=True,
    )

    # Re-rated: 2 content prompts and 1 behavior call per tape.
    self.assertLen(judge.content_prompts, 2)
    self.assertLen(judge.behavior_payloads, 1)
    self.assertEqual(
        self._saved_rating("0001_miss").get("model_vad"), rerun_vad
    )
    self.assertEqual(summary.get("model_vad"), rerun_vad)
    self.assertEqual(validation.validate_ratings_dir(self.out_dir), {})


if __name__ == "__main__":
  absltest.main()
