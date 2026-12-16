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

"""Tests for the `liveav_bench` command line."""

from __future__ import annotations

import array
import contextlib
import hashlib
import importlib
import io
import json
import os
import sys
import tarfile
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import audio_io
from liveav_bench import cli
from liveav_bench import dataset
from liveav_bench import download
from liveav_bench import inference
from liveav_bench import rating
from liveav_bench import rollout_io
from liveav_bench import schemas
from liveav_bench import test_utils
from liveav_bench import transcription
from liveav_bench import validation
from liveav_bench.autorater import judge as judge_lib
from liveav_bench.clients import mock as mock_client
from liveav_bench.metrics import scoring
from liveav_bench.metrics import vad as vad_lib

# pylint: disable=g-import-not-at-top
try:
  from liveav_bench.clients import gemini_live
except ImportError:
  gemini_live = cast(Any, None)

try:
  from liveav_bench.clients import gemini_interactions
except ImportError:
  gemini_interactions = cast(Any, None)

try:
  from liveav_bench.clients import openai_realtime
except ImportError:
  openai_realtime = cast(Any, None)

try:
  from liveav_bench.clients import qwen_omni
except ImportError:
  qwen_omni = cast(Any, None)
# pylint: enable=g-import-not-at-top


def _write_rollout(
    rollouts_dir: str,
    tape_id: str,
    *,
    voiced: bool = True,
    with_transcript: bool = False,
    with_events: bool = True,
) -> str:
  """Writes a valid rollout folder under `rollouts_dir/<tape_id>/`."""
  rollout_dir = os.path.join(rollouts_dir, tape_id)
  os.makedirs(rollout_dir, exist_ok=True)
  raw_exp = test_utils.expectations(tape_id)
  pcm = (
      test_utils.user_audio(raw_exp)
      if voiced
      else bytes(2 * round(test_utils.DURATION_S * test_utils.SAMPLE_RATE))
  )
  audio_io.write_pcm16(
      os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME),
      pcm,
      test_utils.SAMPLE_RATE,
  )
  test_utils.write_json(
      os.path.join(rollout_dir, schemas.ROLLOUT_FILENAME),
      {
          "format_version": schemas.FORMAT_VERSION,
          "tape_id": tape_id,
          "duration_s": test_utils.DURATION_S,
          "output_sample_rate": test_utils.SAMPLE_RATE,
          "client": {"client": "mock"},
      },
  )
  if with_events:
    events_path = os.path.join(rollout_dir, schemas.EVENTS_FILENAME)
    events: list[dict[str, Any]] = [{"t_sec": 0.0, "type": "session_start"}]
    if voiced:
      bytes_per_sec = test_utils.SAMPLE_RATE * 2
      events.extend([
          {
              "t_sec": 7.2,
              "type": "audio",
              "play_at_s": 7.2,
              "bytes": bytes_per_sec,
          },
          {"t_sec": 7.3, "type": "output_transcript", "text": "It is green."},
          {"t_sec": 8.2, "type": "turn_complete"},
          {
              "t_sec": 14.2,
              "type": "audio",
              "play_at_s": 14.2,
              "bytes": bytes_per_sec,
          },
          {"t_sec": 14.3, "type": "output_transcript", "text": "Bracket."},
          {"t_sec": 15.2, "type": "turn_complete"},
          {
              "t_sec": 24.4,
              "type": "audio",
              "play_at_s": 24.4,
              "bytes": bytes_per_sec,
          },
          {"t_sec": 24.5, "type": "output_transcript", "text": "Panel on."},
          {"t_sec": 25.4, "type": "turn_complete"},
      ])
    with open(events_path, "wt", encoding="utf-8") as f:
      for event in events:
        f.write(json.dumps(event) + "\n")
  if with_transcript:
    words: list[dict[str, Any]] = []
    if voiced:
      words = [
          {"text": "It", "start_s": 7.2, "end_s": 7.5},
          {"text": "is", "start_s": 7.5, "end_s": 7.8},
          {"text": "green.", "start_s": 7.8, "end_s": 8.2},
          {"text": "Bracket.", "start_s": 14.2, "end_s": 15.0},
          {"text": "Panel", "start_s": 24.4, "end_s": 24.8},
          {"text": "on.", "start_s": 24.8, "end_s": 25.4},
      ]
    test_utils.write_json(
        os.path.join(rollout_dir, schemas.TRANSCRIPT_FILENAME),
        {
            "format_version": schemas.FORMAT_VERSION,
            "text": " ".join(w["text"] for w in words),
            "words": words,
        },
    )
  return rollout_dir


_REAL_ENERGY_MODEL_VAD = vad_lib.EnergyModelVad


class _FakeOfficialModelVad:
  """Pure-stdlib `SileroModelVad` stand-in returning official provenance."""

  def __init__(
      self,
      floor_dbfs: float = vad_lib.DEFAULT_MODEL_VAD_FLOOR_DBFS,
      threshold: float = vad_lib.DEFAULT_SILERO_THRESHOLD,
      model_path: str | None = None,
  ) -> None:
    self._energy = _REAL_ENERGY_MODEL_VAD(floor_dbfs=floor_dbfs)
    if not 0.0 < threshold <= 1.0:
      raise vad_lib.VadConfigError(
          f"threshold must be in (0, 1], got {threshold!r}"
      )
    self.floor_dbfs = float(floor_dbfs)
    self.threshold = float(threshold)
    self.model_path = model_path

  def preflight(self) -> None:
    pass

  def describe(self) -> dict[str, Any]:
    return {
        "backend": vad_lib.DEFAULT_MODEL_VAD_BACKEND,
        "floor_dbfs": self.floor_dbfs,
        "threshold": self.threshold,
        "model_version": vad_lib.OFFICIAL_SILERO_MODEL_VERSION,
    }

  def __call__(self, samples: array.array[int], sample_rate: int) -> list[bool]:
    return self._energy(samples, sample_rate)


class _FakeGeminiJudge(judge_lib.MockJudge):
  """Pure-stdlib `GeminiJudge` stand-in with official defaults."""

  name = "gemini"

  def __init__(self, model, *, api_key=None, base_url=None):
    del api_key, base_url
    super().__init__(model=model)

  def describe(self) -> dict[str, Any]:
    return {
        "judge": "gemini",
        "model": self.model,
    }


class CliTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.root = self.create_tempdir().full_path
    self.tapes_dir = os.path.join(self.root, "tapes")

  def _run(self, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
      code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()

  def test_main_uses_sys_argv_when_argv_is_none(self):
    test_utils.write_tape(self.tapes_dir, "a")
    out, err = io.StringIO(), io.StringIO()
    argv = ["liveav_bench", "validate", f"--tapes_dir={self.tapes_dir}"]

    with (
        mock.patch.object(sys, "argv", argv),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ):
      code = cli.main()

    self.assertEqual(
        (code, out.getvalue(), err.getvalue()),
        (0, "All checked folders follow FORMATS.md.\n", ""),
    )

  def test_parse_args_defaults(self):
    args = cli.parse_args(["download"])
    self.assertEqual(
        (args.command, args.source, args.tapes_dir, args.sha256),
        ("download", None, "tapes", None),
    )

    validate_args = cli.parse_args(["validate"])
    self.assertEqual(
        (
            validate_args.command,
            validate_args.tapes_dir,
            validate_args.rollouts_dir,
            validate_args.tapes,
            validate_args.skip_media,
        ),
        ("validate", "tapes", None, None, False),
    )

    infer_args = cli.parse_args(["infer", "--rollouts_dir=r"])
    self.assertEqual(
        (
            infer_args.command,
            infer_args.tapes_dir,
            infer_args.rollouts_dir,
            infer_args.client,
            infer_args.model,
            infer_args.tapes,
            infer_args.num_workers,
            infer_args.skip_existing,
            infer_args.no_video,
            infer_args.system_instruction,
            infer_args.thinking_level,
        ),
        (
            "infer",
            "tapes",
            "r",
            "gemini_live",
            None,
            None,
            1,
            False,
            False,
            None,
            None,
        ),
    )

  @parameterized.named_parameters(
      ("no_subcommand", []),
      ("infer_missing_rollouts_dir", ["infer"]),
      ("download_abbreviated_flag", ["download", "--sourc=x"]),
      ("validate_abbreviated_flag", ["validate", "--tapes_di=t"]),
      ("infer_abbreviated_flag", ["infer", "--tapes_di=t", "--rollouts_dir=r"]),
      (
          "infer_unknown_client",
          ["infer", "--tapes_dir=t", "--rollouts_dir=r", "--client=unknown"],
      ),
  )
  def test_parse_args_rejects_missing_or_abbreviated_flags(self, bad_argv):
    with contextlib.redirect_stderr(io.StringIO()):
      with self.assertRaises(SystemExit) as cm:
        cli.main(bad_argv)
    self.assertEqual(cm.exception.code, 2)

  def test_download_unpacks_archive_with_sha256_and_exits_0(self):
    source_dir = os.path.join(self.root, "source")
    test_utils.write_tape(source_dir, "a")
    test_utils.write_tape(source_dir, "b")
    archive = os.path.join(self.root, "tapes.tar.gz")
    with tarfile.open(archive, "w:gz") as f:
      f.add(os.path.join(source_dir, "a"), arcname="a")
      f.add(os.path.join(source_dir, "b"), arcname="b")
    with open(archive, "rb") as f:
      sha256 = hashlib.sha256(f.read()).hexdigest()

    result = self._run(
        "download",
        f"--source={archive}",
        f"--tapes_dir={self.tapes_dir}",
        f"--sha256={sha256}",
    )

    self.assertEqual(result, (0, f"Wrote 2 tapes to {self.tapes_dir}.\n", ""))
    self.assertEqual(sorted(os.listdir(self.tapes_dir)), ["a", "b"])

  def test_download_with_invalid_tape_exits_2(self):
    source_dir = os.path.join(self.root, "source")
    test_utils.write_tape(
        source_dir, "a", raw_expectations=test_utils.expectations("x")
    )
    archive = os.path.join(self.root, "bad.tar.gz")
    with tarfile.open(archive, "w:gz") as f:
      f.add(os.path.join(source_dir, "a"), arcname="a")

    code, out, err = self._run(
        "download", f"--source={archive}", f"--tapes_dir={self.tapes_dir}"
    )

    self.assertEqual(code, 2)
    self.assertEqual(out, f"Wrote 1 tapes to {self.tapes_dir}.\n")
    self.assertIn(
        "a:\n  - expectations.json: `tape_id` 'x' does not match", err
    )

  def test_download_failure_and_os_error_exit_1(self):
    code, out, err = self._run("download", f"--tapes_dir={self.tapes_dir}")
    self.assertEqual(code, 1)
    self.assertEqual(out, "")
    self.assertStartsWith(err, "Download failed: No tape source given.")

    source_dir = os.path.join(self.root, "source")
    test_utils.write_tape(source_dir, "a")
    archive = os.path.join(self.root, "tapes.tar.gz")
    with tarfile.open(archive, "w:gz") as f:
      f.add(os.path.join(source_dir, "a"), arcname="a")
    sha_code, sha_out, sha_err = self._run(
        "download",
        f"--source={archive}",
        f"--tapes_dir={self.tapes_dir}",
        f"--sha256={'0' * 64}",
    )
    self.assertEqual(sha_code, 1)
    self.assertEqual(sha_out, "")
    self.assertStartsWith(sha_err, "Download failed: SHA-256 mismatch:")

    with mock.patch.object(
        download, "download_tapes", side_effect=OSError("disk full")
    ):
      os_run = self._run(
          "download", f"--source={archive}", f"--tapes_dir={self.tapes_dir}"
      )
    self.assertEqual(os_run, (1, "", "Download failed: disk full\n"))

  def test_validate_valid_tapes_exits_0(self):
    test_utils.write_tape(self.tapes_dir, "a")

    result = self._run("validate", f"--tapes_dir={self.tapes_dir}")

    self.assertEqual(
        result, (0, "All checked folders follow FORMATS.md.\n", "")
    )

  def test_validate_exits_2_and_reports_tapes_and_rollouts(self):
    test_utils.write_tape(
        self.tapes_dir, "a", raw_expectations=test_utils.expectations("x")
    )
    os.makedirs(os.path.join(self.root, "rollouts", "a"))

    code, out, err = self._run(
        "validate",
        f"--tapes_dir={self.tapes_dir}",
        f"--rollouts_dir={os.path.join(self.root, 'rollouts')}",
    )

    self.assertEqual(code, 2)
    self.assertEqual(out, "")
    self.assertIn(
        "a:\n  - expectations.json: `tape_id` 'x' does not match", err
    )
    self.assertIn("rollout a:\n  - missing output.wav", err)

  def test_validate_empty_tapes_dir_exits_2(self):
    os.makedirs(self.tapes_dir, exist_ok=True)

    result = self._run("validate", f"--tapes_dir={self.tapes_dir}")

    self.assertEqual(
        result,
        (
            2,
            "",
            f"Validation failed: No tape folders found in {self.tapes_dir}.\n",
        ),
    )

  def test_validate_skip_media_ignores_missing_media_files(self):
    tape_dir = test_utils.write_tape(self.tapes_dir, "a")
    os.remove(os.path.join(tape_dir, "input.mp4"))
    os.remove(os.path.join(tape_dir, "input.wav"))

    default_code, default_out, default_err = self._run(
        "validate", f"--tapes_dir={self.tapes_dir}"
    )
    skip_run = self._run(
        "validate", f"--tapes_dir={self.tapes_dir}", "--skip_media"
    )

    self.assertEqual(default_code, 2)
    self.assertEqual(default_out, "")
    self.assertIn("missing input.mp4", default_err)
    self.assertEqual(
        skip_run, (0, "All checked folders follow FORMATS.md.\n", "")
    )

  def test_validate_tapes_flag_filters_and_rejects_empty_selection(self):
    test_utils.write_tape(self.tapes_dir, "a")
    test_utils.write_tape(self.tapes_dir, "b")
    test_utils.write_tape(
        self.tapes_dir, "c", raw_expectations=test_utils.expectations("x")
    )
    rollouts_dir = os.path.join(self.root, "rollouts")
    test_utils.write_json(
        os.path.join(rollouts_dir, "a", "error.json"),
        {
            "format_version": 1,
            "tape_id": "a",
            "error": "timeout",
            "traceback": ["TimeoutError"],
        },
    )
    os.makedirs(os.path.join(rollouts_dir, "c"))

    filtered = self._run(
        "validate",
        f"--tapes_dir={self.tapes_dir}",
        f"--rollouts_dir={rollouts_dir}",
        "--tapes= a , b , ",
    )
    self.assertEqual(
        filtered, (0, "All checked folders follow FORMATS.md.\n", "")
    )

    for bad_tapes in ("", " , "):
      with self.subTest(bad_tapes=bad_tapes):
        empty_sel = self._run(
            "validate",
            f"--tapes_dir={self.tapes_dir}",
            f"--tapes={bad_tapes}",
        )
        self.assertEqual(
            empty_sel,
            (
                1,
                "",
                "Validation failed: --tapes must list at least one tape id.\n",
            ),
        )

  def test_validate_missing_directory_exits_1(self):
    missing = os.path.join(self.root, "nonexistent")
    code, out, err = self._run("validate", f"--tapes_dir={missing}")
    self.assertEqual(code, 1)
    self.assertEqual(out, "")
    self.assertStartsWith(err, "Validation failed:")

    test_utils.write_tape(self.tapes_dir, "a")
    rollout_code, rollout_out, rollout_err = self._run(
        "validate",
        f"--tapes_dir={self.tapes_dir}",
        f"--rollouts_dir={missing}",
    )
    self.assertEqual(rollout_code, 1)
    self.assertEqual(rollout_out, "")
    self.assertStartsWith(rollout_err, "Validation failed:")

  def test_main_keyboard_interrupt_exits_130(self):
    with mock.patch.object(
        download, "download_tapes", side_effect=KeyboardInterrupt
    ):
      result = self._run("download", "--source=x")

    self.assertEqual(result, (130, "", "Interrupted.\n"))

  def test_infer_mock_client_streams_selected_tapes_and_exits_0(self):
    test_utils.write_tape(self.tapes_dir, "a")
    test_utils.write_tape(
        self.tapes_dir, "b", raw_expectations=test_utils.expectations("x")
    )
    rollouts_dir = os.path.join(self.root, "rollouts")
    seen = {}

    async def fake_run_inference(
        tapes,
        out_dir,
        factory,
        *,
        num_workers,
        skip_existing,
        video,
        on_done,
    ):
      seen["tape_ids"] = [t.tape_id for t in tapes]
      seen["out_dir"] = out_dir
      seen["client"] = factory()
      seen["opts"] = (num_workers, skip_existing, video)
      tape_result = inference.TapeResult("a", "completed", sessions=1)
      on_done(tape_result)
      return [tape_result]

    with mock.patch.object(inference, "run_inference", new=fake_run_inference):
      result = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          "--client=mock",
          "--tapes= a , ",
          "--num_workers=2",
          "--skip_existing",
          "--no_video",
      )

    self.assertEqual(
        result,
        (
            0,
            (
                "[1/1] a: completed\n1/1 tapes completed;"
                f" rollouts in {rollouts_dir}.\n"
            ),
            "",
        ),
    )
    self.assertEqual(seen["tape_ids"], ["a"])
    self.assertEqual(seen["out_dir"], rollouts_dir)
    self.assertIsInstance(seen["client"], mock_client.MockClient)
    self.assertEqual(seen["opts"], (2, True, False))

  @absltest.skipIf(gemini_live is None, "liveav_bench[gemini] not installed")
  @parameterized.named_parameters(
      (
          "defaults",
          [],
          {
              "client": "gemini_live",
              "model": (
                  gemini_live.DEFAULT_MODEL if gemini_live is not None else ""
              ),
              "system_instruction": None,
              "thinking_level": None,
              "context_window_compression": "sliding_window",
              "session_resumption": True,
          },
      ),
      (
          "custom_flags",
          [
              "--model=gemini-3.8-live-extended-thinking",
              "--system_instruction=Be brief.",
              "--thinking_level=low",
          ],
          {
              "client": "gemini_live",
              "model": "gemini-3.8-live-extended-thinking",
              "system_instruction": "Be brief.",
              "thinking_level": "low",
              "context_window_compression": "sliding_window",
              "session_resumption": True,
          },
      ),
  )
  def test_infer_gemini_live_client_builds_expected_config(
      self, extra_flags: list[str], expected_describe: dict[str, object]
  ):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    built_clients = []
    preflight_connects = 0

    @contextlib.asynccontextmanager
    async def fake_connect(client_self, resume_handle=None):
      nonlocal preflight_connects
      del client_self, resume_handle
      preflight_connects += 1
      yield mock.MagicMock()

    async def fake_run_inference(tapes, out_dir, factory, **kwargs):
      del tapes, out_dir
      built_clients.append(factory())
      tape_result = inference.TapeResult("a", "completed", sessions=1)
      kwargs["on_done"](tape_result)
      return [tape_result]

    with (
        mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True),
        mock.patch.object(
            gemini_live.GeminiLiveClient, "connect", new=fake_connect
        ),
        mock.patch.object(inference, "run_inference", new=fake_run_inference),
    ):
      result = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          *extra_flags,
      )

    self.assertEqual(
        result,
        (
            0,
            (
                "[1/1] a: completed\n1/1 tapes completed;"
                f" rollouts in {rollouts_dir}.\n"
            ),
            "",
        ),
    )
    self.assertEqual(preflight_connects, 1)
    self.assertLen(built_clients, 1)
    self.assertEqual(built_clients[0].describe(), expected_describe)

  @absltest.skipIf(gemini_live is None, "liveav_bench[gemini] not installed")
  def test_infer_preflight_connect_retries_transient_os_error_once(self):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    attempts = 0

    @contextlib.asynccontextmanager
    async def flaky_connect(client_self, resume_handle=None):
      nonlocal attempts
      del client_self, resume_handle
      attempts += 1
      if attempts == 1:
        raise ConnectionError("transient handshake drop")
      yield mock.MagicMock()

    async def fake_run_inference(tapes, out_dir, factory, **kwargs):
      del tapes, out_dir, factory
      tape_result = inference.TapeResult("a", "completed", sessions=1)
      kwargs["on_done"](tape_result)
      return [tape_result]

    with (
        mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True),
        mock.patch.object(
            gemini_live.GeminiLiveClient, "connect", new=flaky_connect
        ),
        mock.patch.object(inference, "run_inference", new=fake_run_inference),
    ):
      code, _, err = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
      )

    self.assertEqual((code, err, attempts), (0, "", 2))

  @absltest.skipIf(gemini_live is None, "liveav_bench[gemini] not installed")
  @parameterized.named_parameters(
      ("fatal_auth_or_model_error", RuntimeError("API key not valid"), 1),
      ("repeated_connection_error", ConnectionError("handshake timed out"), 2),
  )
  def test_infer_preflight_connect_failure_aborts_before_streaming(
      self, error: Exception, expected_attempts: int
  ):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    attempts = 0

    @contextlib.asynccontextmanager
    async def fail_connect(client_self, resume_handle=None):
      nonlocal attempts
      del client_self, resume_handle
      attempts += 1
      raise error
      yield  # pragma: no cover

    with (
        mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True),
        mock.patch.object(
            gemini_live.GeminiLiveClient, "connect", new=fail_connect
        ),
        mock.patch.object(inference, "run_inference") as mock_run_inference,
    ):
      result = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
      )

    self.assertEqual(result, (1, "", f"Inference failed: {error}\n"))
    self.assertEqual(attempts, expected_attempts)
    mock_run_inference.assert_not_called()
    self.assertFalse(os.path.exists(rollouts_dir))

  def test_infer_failed_tape_prints_error_and_exits_1(self):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")

    async def fake_run_inference(tapes, out_dir, factory, **kwargs):
      del tapes, out_dir, factory
      tape_result = inference.TapeResult("a", "failed", error="TimeoutError: x")
      kwargs["on_done"](tape_result)
      return [tape_result]

    with mock.patch.object(inference, "run_inference", new=fake_run_inference):
      result = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          "--client=mock",
      )

    self.assertEqual(
        result,
        (
            1,
            (
                "[1/1] a: failed (TimeoutError: x)\n0/1 tapes completed;"
                f" rollouts in {rollouts_dir}.\n"
            ),
            "",
        ),
    )

  def test_infer_missing_gemini_extra_exits_1_before_loading_tapes(self):
    rollouts_dir = os.path.join(self.root, "rollouts")

    with (
        mock.patch.object(
            importlib,
            "import_module",
            side_effect=ImportError("No module named 'google'"),
        ),
        mock.patch.object(dataset, "load_tapes") as mock_load_tapes,
    ):
      code, out, err = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
      )

    self.assertEqual((code, out), (1, ""))
    self.assertIn(
        "install \"liveav_bench[gemini]\" (No module named 'google').", err
    )
    mock_load_tapes.assert_not_called()

  @parameterized.named_parameters(
      (
          "zero_workers",
          ["--client=mock", "--num_workers=0"],
          "--num_workers must be at least 1.",
      ),
      (
          "empty_tapes_flag",
          ["--client=mock", "--tapes= , "],
          "--tapes must list at least one tape id.",
      ),
      (
          "mock_rejects_model",
          ["--client=mock", "--model=m"],
          "not supported with --client=mock",
      ),
      (
          "mock_rejects_system_instruction",
          ["--client=mock", "--system_instruction=s"],
          "not supported with --client=mock",
      ),
      (
          "mock_rejects_thinking_level",
          ["--client=mock", "--thinking_level=low"],
          "not supported with --client=mock",
      ),
      ("missing_api_key", [], "GEMINI_API_KEY"),
      (
          "empty_gemini_model",
          ["--model="],
          "model must not be empty",
      ),
      (
          "unknown_thinking_level",
          ["--thinking_level=bogus"],
          "Unknown thinking_level 'bogus'",
      ),
  )
  def test_infer_invalid_flags_or_client_settings_fail_before_loading_tapes(
      self, extra_flags: list[str], error_substring: str
  ):
    if "--client=mock" not in extra_flags and gemini_live is None:
      self.skipTest("liveav_bench[gemini] not installed")
    rollouts_dir = os.path.join(self.root, "rollouts")
    env = (
        {}
        if error_substring == "GEMINI_API_KEY"
        else {"GEMINI_API_KEY": "test-key"}
    )

    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(dataset, "load_tapes") as mock_load_tapes,
    ):
      code, out, err = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          *extra_flags,
      )

    self.assertEqual((code, out), (1, ""))
    self.assertStartsWith(err, "Inference failed:")
    self.assertIn(error_substring, err)
    mock_load_tapes.assert_not_called()

  def test_infer_missing_tapes_dir_exits_1(self):
    rollouts_dir = os.path.join(self.root, "rollouts")
    missing_dir = os.path.join(self.root, "missing")

    code, out, err = self._run(
        "infer",
        f"--tapes_dir={missing_dir}",
        f"--rollouts_dir={rollouts_dir}",
        "--client=mock",
    )

    self.assertEqual((code, out), (1, ""))
    self.assertStartsWith(err, "Inference failed:")

  def test_infer_empty_tapes_dir_exits_2(self):
    os.makedirs(self.tapes_dir, exist_ok=True)
    rollouts_dir = os.path.join(self.root, "rollouts")

    result = self._run(
        "infer",
        f"--tapes_dir={self.tapes_dir}",
        f"--rollouts_dir={rollouts_dir}",
        "--client=mock",
    )

    self.assertEqual(
        result,
        (
            2,
            "",
            f"Inference failed: No tape folders found in {self.tapes_dir}.\n",
        ),
    )

  def test_infer_invalid_tape_format_exits_2(self):
    test_utils.write_tape(
        self.tapes_dir, "bad", raw_expectations=test_utils.expectations("x")
    )
    rollouts_dir = os.path.join(self.root, "rollouts")

    code, out, err = self._run(
        "infer",
        f"--tapes_dir={self.tapes_dir}",
        f"--rollouts_dir={rollouts_dir}",
        "--client=mock",
    )

    self.assertEqual((code, out), (2, ""))
    self.assertIn("`tape_id` 'x' does not match", err)

  @parameterized.named_parameters(
      ("os_error", OSError("read-only filesystem"), "read-only filesystem"),
      ("value_error", ValueError("duplicate tape"), "duplicate tape"),
  )
  def test_infer_runtime_error_exits_1(
      self, error: Exception, expected_message: str
  ):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")

    async def fail(*args, **kwargs):
      del args, kwargs
      raise error

    with mock.patch.object(inference, "run_inference", new=fail):
      result = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          "--client=mock",
      )

    self.assertEqual(result, (1, "", f"Inference failed: {expected_message}\n"))

  def test_parse_args_transcribe_rate_score_and_validate_ratings_defaults(self):
    val_args = cli.parse_args(["validate", "--ratings_dir=rat"])
    self.assertEqual(val_args.ratings_dir, "rat")
    self.assertIsNone(cli.parse_args(["validate"]).ratings_dir)

    tx_args = cli.parse_args(["transcribe"])
    self.assertEqual(
        (
            tx_args.command,
            tx_args.rollouts_dir,
            tx_args.tapes,
            tx_args.backend,
            tx_args.model,
            tx_args.base_url,
            tx_args.num_workers,
            tx_args.skip_existing,
        ),
        ("transcribe", "rollouts", None, "gemini", None, None, 1, False),
    )

    rate_args = cli.parse_args(["rate", "--output_dir=out"])
    self.assertEqual(
        (
            rate_args.command,
            rate_args.tapes_dir,
            rate_args.rollouts_dir,
            rate_args.output_dir,
            rate_args.judge,
            rate_args.judge_model,
            rate_args.base_url,
            rate_args.model_vad,
            rate_args.model_vad_floor_dbfs,
            rate_args.model_vad_threshold,
            rate_args.tapes,
            rate_args.num_workers,
            rate_args.max_judge_concurrency,
            rate_args.skip_existing,
            rate_args.skip_media,
        ),
        (
            "rate",
            "tapes",
            "rollouts",
            "out",
            "gemini",
            None,
            None,
            None,
            vad_lib.DEFAULT_MODEL_VAD_FLOOR_DBFS,
            None,
            None,
            1,
            16,
            False,
            False,
        ),
    )

    score_args = cli.parse_args(["score", "--ratings_dir=rat"])
    self.assertEqual(
        (
            score_args.command,
            score_args.ratings_dir,
            score_args.tapes,
            score_args.as_json,
        ),
        ("score", "rat", None, False),
    )
    self.assertTrue(
        cli.parse_args(["score", "--ratings_dir=rat", "--json"]).as_json
    )

  @parameterized.named_parameters(
      ("validate_ratings_abbrev", ["validate", "--ratings_di=rat"]),
      ("transcribe_abbrev", ["transcribe", "--backen=events"]),
      ("transcribe_unknown_backend", ["transcribe", "--backend=whisper"]),
      ("rate_missing_output_dir", ["rate"]),
      ("rate_abbrev", ["rate", "--output_di=out"]),
      ("rate_unknown_judge", ["rate", "--output_dir=out", "--judge=unknown"]),
      (
          "rate_unknown_model_vad",
          ["rate", "--output_dir=out", "--model_vad=webrtc"],
      ),
      (
          "rate_model_vad_abbrev",
          ["rate", "--output_dir=out", "--model_va=energy"],
      ),
      ("score_missing_ratings_dir", ["score"]),
      ("score_abbrev", ["score", "--ratings_di=rat"]),
  )
  def test_parse_args_rejects_bad_eval_flags(self, bad_argv: list[str]):
    with contextlib.redirect_stderr(io.StringIO()):
      with self.assertRaises(SystemExit) as cm:
        cli.main(bad_argv)
    self.assertEqual(cm.exception.code, 2)

  def _make_mock_ratings_dir(
      self, ratings_dir: str, tape_ids: tuple[str, ...] = ("a",)
  ) -> None:
    rollouts_dir = os.path.join(self.root, "rollouts")
    for tid in tape_ids:
      test_utils.write_tape(self.tapes_dir, tid)
      _write_rollout(rollouts_dir, tid, with_transcript=True)
    code, _, err = self._run(
        "rate",
        f"--tapes_dir={self.tapes_dir}",
        f"--rollouts_dir={rollouts_dir}",
        f"--output_dir={ratings_dir}",
        "--judge=mock",
    )
    self.assertEqual(code, 0, msg=err)

  def test_validate_ratings_dir_valid_standalone_without_genai_exits_0(self):
    ratings_dir = os.path.join(self.root, "ratings")
    self._make_mock_ratings_dir(ratings_dir, ("a", "b"))

    with mock.patch.dict(sys.modules, {"google.genai": None}):
      result = self._run("validate", f"--ratings_dir={ratings_dir}")

    self.assertEqual(
        result, (0, "All checked folders follow FORMATS.md.\n", "")
    )

  def test_validate_ratings_dir_invalid_exits_2(self):
    ratings_dir = os.path.join(self.root, "ratings")
    self._make_mock_ratings_dir(ratings_dir, ("a", "b"))
    bad_path = os.path.join(ratings_dir, "ratings", "b.json")
    with open(bad_path, "rt", encoding="utf-8") as f:
      bad_payload = json.load(f)
    bad_payload["tape_id"] = "wrong_id"
    test_utils.write_json(bad_path, bad_payload)

    code, out, err = self._run(
        "validate",
        f"--tapes_dir={self.tapes_dir}",
        f"--ratings_dir={ratings_dir}",
    )

    self.assertEqual((code, out), (2, ""))
    self.assertIn("rating b:", err)

  def test_validate_ratings_dir_tapes_filter_selects_subset(self):
    ratings_dir = os.path.join(self.root, "ratings")
    self._make_mock_ratings_dir(ratings_dir, ("a", "b"))
    bad_path = os.path.join(ratings_dir, "ratings", "b.json")
    with open(bad_path, "rt", encoding="utf-8") as f:
      bad_payload = json.load(f)
    bad_payload["tape_id"] = "wrong_id"
    test_utils.write_json(bad_path, bad_payload)

    result = self._run(
        "validate",
        f"--tapes_dir={self.tapes_dir}",
        f"--ratings_dir={ratings_dir}",
        "--tapes=a",
    )

    self.assertEqual(
        result, (0, "All checked folders follow FORMATS.md.\n", "")
    )

  def test_validate_missing_ratings_dir_exits_1(self):
    missing = os.path.join(self.root, "missing_ratings")
    code, out, err = self._run("validate", f"--ratings_dir={missing}")
    self.assertEqual((code, out), (1, ""))
    self.assertStartsWith(err, "Validation failed:")

  def test_validate_no_flags_checks_default_tapes_dir_in_cwd(self):
    test_utils.write_tape(self.tapes_dir, "a")
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(self.root)

    result = self._run("validate")

    self.assertEqual(
        result, (0, "All checked folders follow FORMATS.md.\n", "")
    )

  @parameterized.named_parameters(
      ("rollouts_only", "--rollouts_dir=rollouts"),
      ("ratings_only", "--ratings_dir=ratings"),
  )
  def test_validate_standalone_dir_skips_default_tapes_dir_in_cwd(
      self, dir_flag: str
  ):
    ratings_dir = os.path.join(self.root, "ratings")
    self._make_mock_ratings_dir(ratings_dir, ("a",))
    os.remove(os.path.join(self.tapes_dir, "a", "input.mp4"))
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(self.root)

    result = self._run("validate", dir_flag)

    self.assertEqual(
        result, (0, "All checked folders follow FORMATS.md.\n", "")
    )

  def test_validate_standalone_empty_rollouts_dir_exits_2(self):
    empty_rollouts = os.path.join(self.root, "empty_rollouts")
    os.makedirs(empty_rollouts, exist_ok=True)

    result = self._run("validate", f"--rollouts_dir={empty_rollouts}")

    self.assertEqual(
        result,
        (
            2,
            "",
            (
                "Validation failed: No rollout folders found in"
                f" {empty_rollouts}.\n"
            ),
        ),
    )

  def test_validate_standalone_rollouts_dir_missing_selected_tape_exits_2(self):
    rollouts_dir = os.path.join(self.root, "rollouts")
    _write_rollout(rollouts_dir, "a")

    code, out, err = self._run(
        "validate",
        f"--rollouts_dir={rollouts_dir}",
        "--tapes=a,missing_id",
    )

    self.assertEqual((code, out), (2, ""))
    self.assertEqual(err, "rollout missing_id:\n  - no rollout folder\n")

  def test_transcribe_events_backend_without_genai_exits_0(self):
    rollouts_dir = os.path.join(self.root, "rollouts")
    rollout_dir = _write_rollout(rollouts_dir, "a", with_events=True)

    with mock.patch.dict(sys.modules, {"google.genai": None}):
      code, out, err = self._run(
          "transcribe",
          f"--rollouts_dir={rollouts_dir}",
          "--backend=events",
      )

    self.assertEqual((code, err), (0, ""))
    self.assertIn("[1/1] a: completed", out)
    self.assertIn("1/1 tapes transcribed (0 skipped, 0 failed)", out)
    tx = rollout_io.read_transcript(
        os.path.join(rollout_dir, schemas.TRANSCRIPT_FILENAME)
    )
    self.assertIn("green", tx.text)

  def test_transcribe_gemini_preflights_before_scanning_and_hides_key(self):
    rollouts_dir = os.path.join(self.root, "rollouts")
    _write_rollout(rollouts_dir, "a", with_events=True)
    _write_rollout(rollouts_dir, "b", with_events=True)
    events_log: list[str] = []
    seen_kwargs: dict[str, Any] = {}
    orig_validate = validation.validate_rollouts_dir

    class _FakeGeminiTranscriber(transcription.Transcriber):
      name = "gemini"

      def __init__(self, model, *, api_key=None, base_url=None):
        seen_kwargs["init"] = (model, api_key, base_url)

      def preflight(self) -> None:
        events_log.append("preflight")

      async def transcribe(
          self, wav_path: str, rollout_dir: str
      ) -> schemas.Transcript:
        del wav_path, rollout_dir
        events_log.append("transcribe")
        return schemas.Transcript.from_words((
            schemas.Word(text="hello", start_s=0.1, end_s=0.4),
        ))

    def _spy_validate(rdir, tids=None):
      events_log.append("scan")
      return orig_validate(rdir, tids)

    with (
        mock.patch.dict(
            os.environ, {"GEMINI_API_KEY": "secret-tx-token"}, clear=True
        ),
        mock.patch.object(
            transcription, "GeminiTranscriber", new=_FakeGeminiTranscriber
        ),
        mock.patch.object(
            validation,
            "validate_rollouts_dir",
            autospec=True,
            side_effect=_spy_validate,
        ),
    ):
      code, out, err = self._run(
          "transcribe",
          f"--rollouts_dir={rollouts_dir}",
          "--tapes=a",
          "--model=custom-asr",
          "--base_url=http://localhost:8123",
          "--num_workers=2",
          "--skip_existing",
      )

    self.assertEqual((code, err), (0, ""))
    self.assertEqual(
        events_log, ["preflight", "scan", "preflight", "transcribe"]
    )
    self.assertEqual(
        seen_kwargs["init"],
        ("custom-asr", "secret-tx-token", "http://localhost:8123"),
    )
    self.assertNotIn("secret-tx-token", out)
    self.assertNotIn("secret-tx-token", err)

  @parameterized.named_parameters(
      (
          "zero_workers",
          ["--backend=events", "--num_workers=0"],
          "--num_workers must be at least 1.",
      ),
      (
          "empty_tapes",
          ["--backend=events", "--tapes= , "],
          "--tapes must list at least one tape id.",
      ),
      (
          "events_rejects_model",
          ["--backend=events", "--model=m"],
          "not supported with --backend=events",
      ),
      (
          "events_rejects_base_url",
          ["--backend=events", "--base_url=http://localhost:8000"],
          "not supported with --backend=events",
      ),
      (
          "empty_base_url",
          ["--base_url=   "],
          "base_url must not be empty",
      ),
      (
          "empty_model",
          ["--model="],
          "model must not be empty",
      ),
      ("missing_api_key", [], "GEMINI_API_KEY", {}),
      ("whitespace_api_key", [], "GEMINI_API_KEY", {"GEMINI_API_KEY": "   "}),
  )
  def test_transcribe_invalid_flags_or_config_fail_before_scanning(
      self,
      extra_flags: list[str],
      expected_error: str,
      env_override: dict[str, str] | None = None,
  ):
    rollouts_dir = os.path.join(self.root, "rollouts")
    env = (
        {"GEMINI_API_KEY": "k"} if env_override is None else dict(env_override)
    )

    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(
            validation, "validate_rollouts_dir", autospec=True
        ) as mock_validate,
    ):
      code, out, err = self._run(
          "transcribe", f"--rollouts_dir={rollouts_dir}", *extra_flags
      )

    self.assertEqual((code, out), (1, ""))
    self.assertStartsWith(err, "Transcription failed:")
    self.assertIn(expected_error, err)
    mock_validate.assert_not_called()

  def test_transcribe_missing_gemini_extra_exits_1_before_scanning(self):
    rollouts_dir = os.path.join(self.root, "rollouts")

    with (
        mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}, clear=True),
        mock.patch.dict(sys.modules, {"google.genai": None}),
        mock.patch.object(
            validation, "validate_rollouts_dir", autospec=True
        ) as mock_validate,
    ):
      code, out, err = self._run("transcribe", f"--rollouts_dir={rollouts_dir}")

    self.assertEqual((code, out), (1, ""))
    self.assertIn('install "liveav_bench[gemini]"', err)
    mock_validate.assert_not_called()

  @absltest.skipIf(gemini_live is None, "liveav_bench[gemini] not installed")
  def test_transcribe_preflight_failure_redacts_secret_and_exits_1(self):
    rollouts_dir = os.path.join(self.root, "rollouts")

    with (
        mock.patch.dict(
            os.environ, {"GEMINI_API_KEY": "secret-tx-key"}, clear=True
        ),
        mock.patch.object(
            transcription.GeminiTranscriber,
            "preflight",
            autospec=True,
            side_effect=transcription.TranscriberConfigError(
                "rejected key secret-tx-key"
            ),
        ),
        mock.patch.object(
            validation, "validate_rollouts_dir", autospec=True
        ) as mock_validate,
    ):
      code, out, err = self._run("transcribe", f"--rollouts_dir={rollouts_dir}")

    self.assertEqual((code, out), (1, ""))
    self.assertIn("[REDACTED]", err)
    self.assertNotIn("secret-tx-key", err)
    mock_validate.assert_not_called()

  def test_transcribe_missing_rollouts_dir_exits_1(self):
    missing_dir = os.path.join(self.root, "missing_rollouts")

    code, _, err = self._run(
        "transcribe", f"--rollouts_dir={missing_dir}", "--backend=events"
    )

    self.assertEqual(code, 1)
    self.assertStartsWith(err, "Transcription failed:")

  def test_transcribe_empty_rollouts_dir_exits_2(self):
    empty_dir = os.path.join(self.root, "empty_rollouts")
    os.makedirs(empty_dir, exist_ok=True)

    code, _, err = self._run(
        "transcribe", f"--rollouts_dir={empty_dir}", "--backend=events"
    )

    self.assertEqual(code, 2)
    self.assertIn("No rollout folders found", err)

  def test_transcribe_missing_selected_tape_exits_2(self):
    rollouts_dir = os.path.join(self.root, "rollouts")
    _write_rollout(rollouts_dir, "a", with_events=True)

    code, _, err = self._run(
        "transcribe",
        f"--rollouts_dir={rollouts_dir}",
        "--backend=events",
        "--tapes=missing_tape",
    )

    self.assertEqual(code, 2)
    self.assertIn("no rollout folder", err)

  def test_transcribe_failed_tape_exits_1(self):
    rollouts_dir = os.path.join(self.root, "rollouts")
    _write_rollout(rollouts_dir, "a", voiced=True, with_events=False)

    code, out, _ = self._run(
        "transcribe", f"--rollouts_dir={rollouts_dir}", "--backend=events"
    )

    self.assertEqual(code, 1)
    self.assertIn("[1/1] a: failed", out)
    self.assertIn("0/1 tapes transcribed (0 skipped, 1 failed)", out)

  def test_rate_mock_judge_without_genai_exits_0_and_warns_unofficial(self):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")
    _write_rollout(rollouts_dir, "a", with_transcript=True)

    with mock.patch.dict(sys.modules, {"google.genai": None}):
      code, out, err = self._run(
          "rate",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          f"--output_dir={output_dir}",
          "--judge=mock",
      )

    self.assertEqual(code, 0)
    self.assertIn("warning: judge backend 'mock' is not the official", err)
    self.assertIn("[1/1] a: completed", out)
    self.assertIn("Rollouts: 1 scored, 0 failed", out)
    self.assertEqual(validation.validate_ratings_dir(output_dir), {})

  def test_rate_gemini_official_defaults_preflights_first_and_hides_key(self):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")
    _write_rollout(rollouts_dir, "a", with_transcript=True)
    call_order: list[str] = []
    orig_load_tapes = dataset.load_tapes

    class _FakeOfficialJudge(judge_lib.MockJudge):
      name = "gemini"

      def __init__(self, model, *, api_key=None, base_url=None):
        del api_key
        super().__init__(model=model)
        self.base_url = base_url

      def preflight(self) -> None:
        call_order.append("preflight")

      def describe(self) -> dict[str, Any]:
        return {
            "judge": "gemini",
            "model": self.model,
        }

      async def aclose(self) -> None:
        call_order.append("aclose")

    def _spy_load_tapes(tdir, tids=None, *, check_media=True):
      call_order.append(f"load_tapes:{check_media}")
      return orig_load_tapes(tdir, tids, check_media=check_media)

    with (
        mock.patch.dict(
            os.environ, {"GEMINI_API_KEY": "secret-judge-token"}, clear=True
        ),
        mock.patch.object(judge_lib, "GeminiJudge", new=_FakeOfficialJudge),
        mock.patch.object(vad_lib, "SileroModelVad", new=_FakeOfficialModelVad),
        mock.patch.object(
            dataset, "load_tapes", autospec=True, side_effect=_spy_load_tapes
        ),
    ):
      code, out, err = self._run(
          "rate",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          f"--output_dir={output_dir}",
      )

    self.assertEqual((code, err), (0, ""))
    self.assertEqual(
        call_order, ["preflight", "load_tapes:True", "preflight", "aclose"]
    )
    self.assertNotIn("secret-judge-token", out)
    for rel in ("summary.json", os.path.join("ratings", "a.json")):
      with open(os.path.join(output_dir, rel), "rt", encoding="utf-8") as f:
        self.assertNotIn("secret-judge-token", f.read())

  def test_rate_custom_judge_flags_forwarded_and_warn_unofficial(self):
    tape_dir = test_utils.write_tape(self.tapes_dir, "a")
    os.remove(os.path.join(tape_dir, "input.mp4"))
    os.remove(os.path.join(tape_dir, "input.wav"))
    test_utils.write_tape(self.tapes_dir, "b")
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")
    _write_rollout(rollouts_dir, "a", with_transcript=True)
    seen: dict[str, Any] = {}

    class _FakeCustomJudge(judge_lib.MockJudge):
      name = "gemini"

      def __init__(self, model, *, api_key=None, base_url=None):
        super().__init__(model=model)
        seen["judge_init"] = (model, api_key, base_url)
        self.base_url = base_url

      def describe(self) -> dict[str, Any]:
        return {
            "judge": "gemini",
            "model": self.model,
            "base_url": self.base_url,
        }

    with (
        mock.patch.dict(
            os.environ, {"GEMINI_API_KEY": "custom-key"}, clear=True
        ),
        mock.patch.object(judge_lib, "GeminiJudge", new=_FakeCustomJudge),
        mock.patch.object(vad_lib, "SileroModelVad", new=_FakeOfficialModelVad),
    ):
      code, out, err = self._run(
          "rate",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          f"--output_dir={output_dir}",
          "--judge_model=custom-judge",
          "--base_url=http://localhost:9001",
          "--tapes=a",
          "--num_workers=2",
          "--max_judge_concurrency=4",
          "--skip_existing",
          "--skip_media",
      )

    self.assertEqual(code, 0)
    self.assertEqual(
        seen["judge_init"],
        ("custom-judge", "custom-key", "http://localhost:9001"),
    )
    self.assertIn("not the official 'gemini-4-hydrogen'", err)
    self.assertIn("custom endpoint 'http://localhost:9001'", err)
    self.assertIn("[1/1] a: completed", out)

  @parameterized.named_parameters(
      (
          "zero_workers",
          ["--judge=mock", "--num_workers=0"],
          "--num_workers must be at least 1.",
      ),
      (
          "zero_concurrency",
          ["--judge=mock", "--max_judge_concurrency=0"],
          "--max_judge_concurrency must be at least 1.",
      ),
      (
          "empty_tapes",
          ["--judge=mock", "--tapes= , "],
          "--tapes must list at least one tape id.",
      ),
      (
          "mock_rejects_judge_model",
          ["--judge=mock", "--judge_model=m"],
          "not supported with --judge=mock",
      ),
      (
          "mock_rejects_base_url",
          ["--judge=mock", "--base_url=http://localhost:8000"],
          "not supported with --judge=mock",
      ),
      (
          "empty_judge_model",
          ["--judge_model="],
          "model must not be empty",
      ),
      ("missing_api_key", [], "GEMINI_API_KEY", {}),
      ("whitespace_api_key", [], "GEMINI_API_KEY", {"GEMINI_API_KEY": "   "}),
  )
  def test_rate_invalid_flags_or_config_fail_before_loading_tapes(
      self,
      extra_flags: list[str],
      expected_error: str,
      env_override: dict[str, str] | None = None,
  ):
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")
    env = (
        {"GEMINI_API_KEY": "k"} if env_override is None else dict(env_override)
    )

    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(
            dataset, "load_tapes", autospec=True
        ) as mock_load_tapes,
    ):
      code, out, err = self._run(
          "rate",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          f"--output_dir={output_dir}",
          *extra_flags,
      )

    self.assertEqual((code, out), (1, ""))
    self.assertStartsWith(err, "Rating failed:")
    self.assertIn(expected_error, err)
    mock_load_tapes.assert_not_called()

  def test_rate_missing_gemini_extra_exits_1_before_loading_tapes(self):
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")

    with (
        mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}, clear=True),
        mock.patch.dict(sys.modules, {"google.genai": None}),
        mock.patch.object(
            dataset, "load_tapes", autospec=True
        ) as mock_load_tapes,
    ):
      code, out, err = self._run(
          "rate",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          f"--output_dir={output_dir}",
      )

    self.assertEqual((code, out), (1, ""))
    self.assertIn('install "liveav_bench[gemini]"', err)
    mock_load_tapes.assert_not_called()

  @absltest.skipIf(gemini_live is None, "liveav_bench[gemini] not installed")
  def test_rate_preflight_failure_redacts_secret_and_exits_1(self):
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")

    with (
        mock.patch.dict(
            os.environ, {"GEMINI_API_KEY": "secret-judge-key"}, clear=True
        ),
        mock.patch.object(
            judge_lib.GeminiJudge,
            "preflight",
            autospec=True,
            side_effect=judge_lib.JudgeConfigError(
                "invalid key secret-judge-key"
            ),
        ),
        mock.patch.object(
            dataset, "load_tapes", autospec=True
        ) as mock_load_tapes,
    ):
      code, out, err = self._run(
          "rate",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          f"--output_dir={output_dir}",
      )

    self.assertEqual((code, out), (1, ""))
    self.assertIn("[REDACTED]", err)
    self.assertNotIn("secret-judge-key", err)
    mock_load_tapes.assert_not_called()

  @absltest.skipIf(gemini_live is None, "liveav_bench[gemini] not installed")
  def test_short_gemini_key_does_not_corrupt_error_and_redacts_url_param(self):
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")

    with (
        mock.patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "a", "GOOGLE_API_KEY": "google-secret-xyz"},
            clear=True,
        ),
        mock.patch.object(
            judge_lib.GeminiJudge,
            "preflight",
            autospec=True,
            side_effect=judge_lib.JudgeConfigError(
                "unauthorized token google-secret-xyz for rate at"
                " https://host/v1?key=url-query-token&foo=1"
            ),
        ),
    ):
      code, out, err = self._run(
          "rate",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          f"--output_dir={output_dir}",
      )

    self.assertEqual((code, out), (1, ""))
    self.assertIn(
        "unauthorized token [REDACTED] for rate at"
        " https://host/v1?key=[REDACTED]&foo=1",
        err,
    )
    self.assertNotIn("google-secret-xyz", err)
    self.assertNotIn("url-query-token", err)

  @parameterized.named_parameters(
      ("empty", ""),
      ("whitespace", "   "),
  )
  def test_blank_gemini_key_falls_back_to_google_api_key_in_rate_and_transcribe(
      self, gemini_val: str
  ):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")
    _write_rollout(rollouts_dir, "a", with_transcript=True)
    seen_judge_keys: list[str | None] = []
    seen_tx_keys: list[str | None] = []

    class _RecordingJudge(judge_lib.MockJudge):
      name = "gemini"

      def __init__(self, model, *, api_key=None, base_url=None):
        del base_url
        seen_judge_keys.append(api_key)
        super().__init__(model=model)

    class _RecordingTranscriber(transcription.EventsTranscriber):
      name = "gemini"

      def __init__(self, model, *, api_key=None, base_url=None):
        del model, base_url
        seen_tx_keys.append(api_key)

    with (
        mock.patch.dict(
            os.environ,
            {
                "GEMINI_API_KEY": gemini_val,
                "GOOGLE_API_KEY": "google-fallback-key",
            },
            clear=True,
        ),
        mock.patch.object(judge_lib, "GeminiJudge", new=_RecordingJudge),
        mock.patch.object(vad_lib, "SileroModelVad", new=_FakeOfficialModelVad),
        mock.patch.object(
            transcription, "GeminiTranscriber", new=_RecordingTranscriber
        ),
    ):
      rate_code, _, _ = self._run(
          "rate",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          f"--output_dir={output_dir}",
      )
      tx_code, _, _ = self._run(
          "transcribe",
          f"--rollouts_dir={rollouts_dir}",
          "--skip_existing",
      )

    self.assertEqual((rate_code, tx_code), (0, 0))
    self.assertEqual(seen_judge_keys, ["google-fallback-key"])
    self.assertEqual(seen_tx_keys, ["google-fallback-key"])

  def test_rate_missing_tapes_dir_exits_1(self):
    missing_dir = os.path.join(self.root, "missing")
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")

    code, _, err = self._run(
        "rate",
        f"--tapes_dir={missing_dir}",
        f"--rollouts_dir={rollouts_dir}",
        f"--output_dir={output_dir}",
        "--judge=mock",
    )

    self.assertEqual(code, 1)
    self.assertIn("Rating failed:", err)

  def test_rate_empty_tapes_dir_exits_2(self):
    os.makedirs(self.tapes_dir, exist_ok=True)
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")

    code, _, err = self._run(
        "rate",
        f"--tapes_dir={self.tapes_dir}",
        f"--rollouts_dir={rollouts_dir}",
        f"--output_dir={output_dir}",
        "--judge=mock",
    )

    self.assertEqual(code, 2)
    self.assertIn("No tape folders found", err)

  def test_rate_missing_rollouts_dir_exits_1(self):
    test_utils.write_tape(self.tapes_dir, "a")
    missing_dir = os.path.join(self.root, "missing")
    output_dir = os.path.join(self.root, "ratings")

    code, _, err = self._run(
        "rate",
        f"--tapes_dir={self.tapes_dir}",
        f"--rollouts_dir={missing_dir}",
        f"--output_dir={output_dir}",
        "--judge=mock",
    )

    self.assertEqual(code, 1)
    self.assertIn("Rating failed:", err)

  def test_rate_untranscribed_voiced_rollout_exits_2(self):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")
    _write_rollout(
        rollouts_dir, "a", voiced=True, with_transcript=False, with_events=False
    )

    code, _, err = self._run(
        "rate",
        f"--tapes_dir={self.tapes_dir}",
        f"--rollouts_dir={rollouts_dir}",
        f"--output_dir={output_dir}",
        "--judge=mock",
    )

    self.assertEqual(code, 2)
    self.assertIn("liveav_bench transcribe", err)

  def test_rate_failed_tape_prints_score_table_and_exits_1(self):
    test_utils.write_tape(self.tapes_dir, "a")
    test_utils.write_tape(self.tapes_dir, "missing_rollout")
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")
    _write_rollout(rollouts_dir, "a", with_transcript=True)

    code, out, _ = self._run(
        "rate",
        f"--tapes_dir={self.tapes_dir}",
        f"--rollouts_dir={rollouts_dir}",
        f"--output_dir={output_dir}",
        "--judge=mock",
    )

    self.assertEqual(code, 1)
    self.assertIn("missing_rollout: failed", out)
    self.assertIn("Rollouts: 1 scored, 1 failed", out)

  def test_rate_mock_judge_stays_pure_stdlib_without_optional_deps(self):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")
    _write_rollout(rollouts_dir, "a", with_transcript=True)

    blocked = {
        "google.genai": None,
        "numpy": None,
        "onnxruntime": None,
        "silero_vad": None,
    }
    with mock.patch.dict(sys.modules, blocked):
      code, _, err = self._run(
          "rate",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          f"--output_dir={output_dir}",
          "--judge=mock",
      )

    self.assertEqual(code, 0, msg=err)
    self.assertIn("warning: judge backend 'mock' is not the official", err)
    self.assertIn(
        "warning: model VAD backend 'energy' is not the official 'silero'",
        err,
    )
    self.assertEqual(validation.validate_ratings_dir(output_dir), {})
    expected_vad = {
        "backend": "energy",
        "floor_dbfs": vad_lib.DEFAULT_MODEL_VAD_FLOOR_DBFS,
    }
    for rel in ("summary.json", os.path.join("ratings", "a.json")):
      with open(os.path.join(output_dir, rel), "rt", encoding="utf-8") as f:
        self.assertEqual(json.load(f)["model_vad"], expected_vad)

  def test_rate_missing_vad_extra_exits_1_before_loading_tapes(self):
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")

    with (
        mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}, clear=True),
        mock.patch.object(judge_lib, "GeminiJudge", new=_FakeGeminiJudge),
        mock.patch.dict(sys.modules, {"numpy": None, "onnxruntime": None}),
        mock.patch.object(
            dataset, "load_tapes", autospec=True
        ) as mock_load_tapes,
    ):
      code, out, err = self._run(
          "rate",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          f"--output_dir={output_dir}",
      )

    self.assertEqual((code, out), (1, ""))
    self.assertStartsWith(err, "Rating failed:")
    self.assertIn("liveav_bench[vad]", err)
    mock_load_tapes.assert_not_called()

  def test_rate_vad_preflight_runs_before_describe_and_loading_tapes(self):
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")
    calls: list[str] = []

    class _FailingPreflightModelVad(_FakeOfficialModelVad):

      def preflight(self) -> None:
        calls.append("preflight")
        raise vad_lib.VadConfigError("model VAD preflight failed")

      def describe(self) -> dict[str, Any]:
        calls.append("describe")
        return super().describe()

    with (
        mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}, clear=True),
        mock.patch.object(judge_lib, "GeminiJudge", new=_FakeGeminiJudge),
        mock.patch.object(
            vad_lib, "SileroModelVad", new=_FailingPreflightModelVad
        ),
        mock.patch.object(
            dataset, "load_tapes", autospec=True
        ) as mock_load_tapes,
    ):
      code, out, err = self._run(
          "rate",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          f"--output_dir={output_dir}",
      )

    self.assertEqual((code, out), (1, ""))
    self.assertStartsWith(err, "Rating failed:")
    self.assertIn("model VAD preflight failed", err)
    self.assertEqual(calls, ["preflight"])
    mock_load_tapes.assert_not_called()

  @parameterized.named_parameters(
      (
          "nan_floor_dbfs",
          ["--model_vad_floor_dbfs=nan"],
          "floor_dbfs must be finite",
      ),
      (
          "threshold_gt_one",
          ["--model_vad_threshold=1.5"],
          "threshold must be in (0, 1]",
      ),
      (
          "threshold_zero",
          ["--model_vad_threshold=0.0"],
          "threshold must be in (0, 1]",
      ),
      (
          "energy_rejects_threshold",
          ["--model_vad=energy", "--model_vad_threshold=0.5"],
          "--model_vad_threshold is not supported with --model_vad=energy.",
      ),
      (
          "mock_rejects_threshold",
          ["--judge=mock", "--model_vad_threshold=0.5"],
          "--model_vad_threshold is not supported with --model_vad=energy.",
      ),
  )
  def test_rate_invalid_vad_flags_fail_before_loading_tapes(
      self, extra_flags: list[str], expected_error: str
  ):
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")

    with (
        mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}, clear=True),
        mock.patch.object(judge_lib, "GeminiJudge", new=_FakeGeminiJudge),
        mock.patch.object(
            _FakeGeminiJudge, "preflight", autospec=True
        ) as mock_judge_preflight,
        mock.patch.object(
            dataset, "load_tapes", autospec=True
        ) as mock_load_tapes,
    ):
      code, out, err = self._run(
          "rate",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          f"--output_dir={output_dir}",
          *extra_flags,
      )

    self.assertEqual((code, out), (1, ""))
    self.assertStartsWith(err, "Rating failed:")
    self.assertIn(expected_error, err)
    mock_judge_preflight.assert_not_called()
    mock_load_tapes.assert_not_called()

  @parameterized.named_parameters(
      (
          "energy_default_floor",
          ["--model_vad=energy"],
          ("energy", -45.0),
          ("model VAD backend 'energy' is not the official 'silero'",),
          {"backend": "energy", "floor_dbfs": -45.0},
      ),
      (
          "energy_custom_floor",
          ["--model_vad=energy", "--model_vad_floor_dbfs=-60.0"],
          ("energy", -60.0),
          (
              "model VAD backend 'energy' is not the official 'silero'",
              "model VAD floor -60.0 dBFS is not the official -45.0 dBFS",
          ),
          {"backend": "energy", "floor_dbfs": -60.0},
      ),
      (
          "silero_custom_floor_and_threshold",
          [
              "--model_vad=silero",
              "--model_vad_floor_dbfs=-50.0",
              "--model_vad_threshold=0.4",
          ],
          ("silero", -50.0, 0.4),
          (
              "model VAD floor -50.0 dBFS is not the official -45.0 dBFS",
              "model VAD threshold 0.4 is not the official 0.5",
          ),
          {
              "backend": "silero",
              "floor_dbfs": -50.0,
              "threshold": 0.4,
              "model_version": vad_lib.OFFICIAL_SILERO_MODEL_VERSION,
          },
      ),
  )
  def test_rate_custom_vad_flags_forwarded_and_warn_unofficial(
      self,
      extra_flags: list[str],
      expected_vad_call: tuple[Any, ...],
      expected_warnings: tuple[str, ...],
      expected_model_vad: dict[str, Any],
  ):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    output_dir = os.path.join(self.root, "ratings")
    _write_rollout(rollouts_dir, "a", with_transcript=True)
    vad_calls: list[tuple[Any, ...]] = []
    orig_energy = vad_lib.EnergyModelVad

    def _recording_energy(*, floor_dbfs: float):
      vad_calls.append(("energy", floor_dbfs))
      return orig_energy(floor_dbfs=floor_dbfs)

    def _recording_silero(*, floor_dbfs: float, threshold: float):
      vad_calls.append(("silero", floor_dbfs, threshold))
      return _FakeOfficialModelVad(floor_dbfs=floor_dbfs, threshold=threshold)

    with (
        mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}, clear=True),
        mock.patch.object(judge_lib, "GeminiJudge", new=_FakeGeminiJudge),
        mock.patch.object(vad_lib, "EnergyModelVad", new=_recording_energy),
        mock.patch.object(vad_lib, "SileroModelVad", new=_recording_silero),
    ):
      code, out, err = self._run(
          "rate",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          f"--output_dir={output_dir}",
          *extra_flags,
      )

    self.assertEqual(code, 0, msg=err)
    self.assertEqual(vad_calls, [expected_vad_call])
    for warning in expected_warnings:
      self.assertIn(warning, err)
    self.assertIn("[1/1] a: completed", out)
    self.assertEqual(validation.validate_ratings_dir(output_dir), {})
    for rel in ("summary.json", os.path.join("ratings", "a.json")):
      with open(os.path.join(output_dir, rel), "rt", encoding="utf-8") as f:
        self.assertEqual(json.load(f)["model_vad"], expected_model_vad)

  def test_score_table_without_genai_exits_0(self):
    ratings_dir = os.path.join(self.root, "ratings")
    self._make_mock_ratings_dir(ratings_dir, ("a", "b"))
    expected = rating.score_ratings_dir(ratings_dir)

    with mock.patch.dict(sys.modules, {"google.genai": None}):
      code, out, err = self._run("score", f"--ratings_dir={ratings_dir}")

    self.assertEqual((code, err), (0, ""))
    self.assertEqual(out, f"{scoring.format_score_table(expected)}\n")

  def test_score_json_with_tapes_filter_without_genai_exits_0(self):
    ratings_dir = os.path.join(self.root, "ratings")
    self._make_mock_ratings_dir(ratings_dir, ("a", "b"))
    expected_subset = rating.score_ratings_dir(ratings_dir, tape_ids=["a"])

    with mock.patch.dict(sys.modules, {"google.genai": None}):
      code, out, err = self._run(
          "score", f"--ratings_dir={ratings_dir}", "--tapes=a", "--json"
      )

    self.assertEqual((code, err), (0, ""))
    self.assertEqual(json.loads(out), expected_subset)
    self.assertEqual(json.loads(out)["counts"]["num_rollouts_scored"], 1)

  def test_score_against_baseline_prints_comparison_table(self):
    ratings_dir = os.path.join(self.root, "ratings")
    baseline_dir = os.path.join(self.root, "baseline")
    self._make_mock_ratings_dir(ratings_dir, ("a", "b"))
    self._make_mock_ratings_dir(baseline_dir, ("a", "b"))

    code, out, err = self._run(
        "score",
        f"--ratings_dir={ratings_dir}",
        f"--baseline_ratings_dir={baseline_dir}",
    )

    self.assertEqual((code, err), (0, ""))
    self.assertStartsWith(
        out, "[Scorecard difference vs baseline (paired 95% CI)]"
    )

  def test_score_missing_ratings_dir_exits_1(self):
    missing_dir = os.path.join(self.root, "missing_ratings")

    code, _, err = self._run("score", f"--ratings_dir={missing_dir}")

    self.assertEqual(code, 1)
    self.assertStartsWith(err, "Scoring failed:")

  def test_score_unknown_tape_id_exits_2(self):
    ratings_dir = os.path.join(self.root, "ratings")
    self._make_mock_ratings_dir(ratings_dir, ("a",))

    code, _, _ = self._run(
        "score", f"--ratings_dir={ratings_dir}", "--tapes=unknown"
    )

    self.assertEqual(code, 2)

  def test_score_empty_tapes_flag_exits_1(self):
    ratings_dir = os.path.join(self.root, "ratings")
    self._make_mock_ratings_dir(ratings_dir, ("a",))

    code, _, err = self._run(
        "score", f"--ratings_dir={ratings_dir}", "--tapes= , "
    )

    self.assertEqual(code, 1)
    self.assertStartsWith(err, "Scoring failed:")

  def test_score_corrupt_summary_exits_2(self):
    ratings_dir = os.path.join(self.root, "ratings")
    self._make_mock_ratings_dir(ratings_dir, ("a",))
    test_utils.write_json(
        os.path.join(ratings_dir, "summary.json"), {"format_version": 999}
    )

    code, _, _ = self._run("score", f"--ratings_dir={ratings_dir}")

    self.assertEqual(code, 2)

  @absltest.skipIf(
      gemini_interactions is None, "liveav_bench[gemini] not installed"
  )
  def test_infer_gemini_interactions_cli_wiring(self):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    built: list[Any] = []

    @contextlib.asynccontextmanager
    async def fake_connect(client_self, resume_handle=None):
      del client_self, resume_handle
      yield mock.MagicMock()

    async def fake_run_inference(tapes, out_dir, factory, **kwargs):
      del tapes, out_dir
      built.append(factory())
      res = inference.TapeResult("a", "completed", sessions=1)
      kwargs["on_done"](res)
      return [res]

    with (
        mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k-test"}, clear=True),
        mock.patch.object(
            gemini_interactions.GeminiInteractionsClient,
            "connect",
            new=fake_connect,
        ),
        mock.patch.object(inference, "run_inference", new=fake_run_inference),
    ):
      code, _, err = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          "--client=gemini_interactions",
          "--model=gemini-live-duplex-1",
          "--thinking_level=low",
          "--base_url=ws://127.0.0.1:9800/v1beta/interactions/live",
          "--system_instruction=Stay concise.",
      )

    self.assertEqual((code, err), (0, ""))
    self.assertEqual(
        built[0].describe(),
        {
            "client": "gemini_interactions",
            "model": "gemini-live-duplex-1",
            "base_url": "ws://127.0.0.1:9800/v1beta/interactions/live",
            "system_instruction": "Stay concise.",
            "thinking_level": "low",
            "full_duplex": True,
            "silence_dbfs_gate": schemas.VOICE_DBFS,
        },
    )

  @absltest.skipIf(
      openai_realtime is None, "liveav_bench[realtime] not installed"
  )
  def test_infer_openai_realtime_cli_wiring(self):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    built: list[Any] = []

    @contextlib.asynccontextmanager
    async def fake_connect(client_self, resume_handle=None):
      del client_self, resume_handle
      yield mock.MagicMock()

    async def fake_run_inference(tapes, out_dir, factory, **kwargs):
      del tapes, out_dir
      built.append(factory())
      res = inference.TapeResult("a", "completed", sessions=1)
      kwargs["on_done"](res)
      return [res]

    with (
        mock.patch.dict(os.environ, clear=True),
        mock.patch.object(
            openai_realtime.OpenAIRealtimeClient, "connect", new=fake_connect
        ),
        mock.patch.object(inference, "run_inference", new=fake_run_inference),
    ):
      code, _, err = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          "--client=openai_realtime",
          "--model=gpt-realtime-2",
          "--base_url=ws://127.0.0.1:9600/v1/realtime",
          "--max_image_history=45",
          "--system_instruction=See camera.",
      )

    self.assertEqual((code, err), (0, ""))
    self.assertEqual(
        built[0].describe(),
        {
            "client": "openai_realtime",
            "model": "gpt-realtime-2",
            "base_url": "ws://127.0.0.1:9600/v1/realtime",
            "system_instruction": "See camera.",
            "voice": None,
            "input_transcription_model": (
                openai_realtime.DEFAULT_INPUT_TRANSCRIPTION_MODEL
            ),
            "max_image_history": 45,
        },
    )

  @absltest.skipIf(
      openai_realtime is None, "liveav_bench[realtime] not installed"
  )
  def test_infer_openai_realtime_can_override_or_disable_input_transcription(
      self,
  ):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    built: list[Any] = []

    @contextlib.asynccontextmanager
    async def fake_connect(client_self, resume_handle=None):
      del client_self, resume_handle
      yield mock.MagicMock()

    async def fake_run_inference(tapes, out_dir, factory, **kwargs):
      del tapes, out_dir
      built.append(factory())
      res = inference.TapeResult("a", "completed", sessions=1)
      kwargs["on_done"](res)
      return [res]

    with (
        mock.patch.dict(os.environ, clear=True),
        mock.patch.object(
            openai_realtime.OpenAIRealtimeClient, "connect", new=fake_connect
        ),
        mock.patch.object(inference, "run_inference", new=fake_run_inference),
    ):
      code1, _, err1 = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          "--client=openai_realtime",
          "--base_url=ws://127.0.0.1:9600/v1/realtime",
          "--input_transcription_model=gpt-4o-transcribe",
      )
      code2, _, err2 = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          "--client=openai_realtime",
          "--base_url=ws://127.0.0.1:9600/v1/realtime",
          "--input_transcription_model=",
      )
    self.assertEqual((code1, err1), (0, ""))
    self.assertEqual((code2, err2), (0, ""))
    self.assertEqual(
        built[0].describe()["input_transcription_model"], "gpt-4o-transcribe"
    )
    self.assertIsNone(built[0].describe()["max_image_history"])
    self.assertIsNone(built[1].describe()["input_transcription_model"])

  @parameterized.named_parameters(
      (
          "openai_rejects_thinking",
          ["--client=openai_realtime", "--thinking_level=low"],
          "not supported with --client=openai_realtime",
      ),
      (
          "openai_rejects_zero_max_image_history",
          [
              "--client=openai_realtime",
              "--base_url=ws://127.0.0.1:9600/v1/realtime",
              "--max_image_history=0",
          ],
          "max_image_history must be a positive integer",
      ),
      (
          "openai_rejects_compact",
          ["--client=openai_realtime", "--representation_compact=normal"],
          "not supported with --client=openai_realtime",
      ),
      (
          "qwen_rejects_max_image_history",
          ["--client=qwen_omni", "--max_image_history=10"],
          "not supported with --client=qwen_omni",
      ),
      (
          "qwen_rejects_input_transcription_model",
          ["--client=qwen_omni", "--input_transcription_model=whisper-1"],
          "not supported with --client=qwen_omni",
      ),
      (
          "qwen_rejects_thinking",
          ["--client=qwen_omni", "--thinking_level=low"],
          "not supported with --client=qwen_omni",
      ),
      (
          "qwen_rejects_invalid_compact",
          [
              "--client=qwen_omni",
              "--base_url=ws://127.0.0.1:9700/api-ws/v1/realtime",
              "--representation_compact=ultra",
          ],
          "Unknown representation_compact",
      ),
      (
          "gemini_rejects_compact",
          ["--client=gemini_live", "--representation_compact=none"],
          "not supported with --client=gemini_live",
      ),
      (
          "mock_rejects_compact",
          ["--client=mock", "--representation_compact=normal"],
          "not supported with --client=mock",
      ),
      (
          "mock_rejects_proactive_video",
          ["--client=mock", "--proactive_video"],
          "not supported with --client=mock",
      ),
      (
          "openai_rejects_proactive_video",
          ["--client=openai_realtime", "--proactive_video"],
          "not supported with --client=openai_realtime",
      ),
      (
          "qwen_rejects_turn_coverage",
          ["--client=qwen_omni", "--turn_coverage=turn_includes_all_input"],
          "not supported with --client=qwen_omni",
      ),
      (
          "mock_rejects_turn_coverage",
          ["--client=mock", "--turn_coverage=turn_includes_all_input"],
          "not supported with --client=mock",
      ),
      (
          "openai_rejects_turn_coverage",
          [
              "--client=openai_realtime",
              "--turn_coverage=turn_includes_all_input",
          ],
          "not supported with --client=openai_realtime",
      ),
      (
          "qwen_rejects_proactive_video",
          ["--client=qwen_omni", "--proactive_video"],
          "not supported with --client=qwen_omni",
      ),
      (
          "gemini_rejects_max_image_history",
          ["--client=gemini_live", "--max_image_history=10"],
          "not supported with --client=gemini_live",
      ),
      (
          "gemini_rejects_input_transcription_model",
          ["--client=gemini_live", "--input_transcription_model=whisper-1"],
          "not supported with --client=gemini_live",
      ),
      (
          "gemini_rejects_blank_base_url",
          ["--client=gemini_live", "--base_url=   "],
          "base_url must not be empty",
      ),
      (
          "mock_rejects_base_url",
          ["--client=mock", "--base_url=ws://127.0.0.1:9600/v1/realtime"],
          "not supported with --client=mock",
      ),
      (
          "mock_rejects_max_image_history",
          ["--client=mock", "--max_image_history=10"],
          "not supported with --client=mock",
      ),
      (
          "mock_rejects_input_transcription_model",
          ["--client=mock", "--input_transcription_model=whisper-1"],
          "not supported with --client=mock",
      ),
      (
          "mock_rejects_image_detail",
          ["--client=mock", "--image_detail=low"],
          "not supported with --client=mock",
      ),
      (
          "mock_rejects_truncation_retention_ratio",
          ["--client=mock", "--truncation_retention_ratio=0.8"],
          "not supported with --client=mock",
      ),
      (
          "gemini_live_rejects_image_detail",
          ["--client=gemini_live", "--image_detail=low"],
          "not supported with --client=gemini_live",
      ),
      (
          "gemini_live_rejects_truncation_retention_ratio",
          ["--client=gemini_live", "--truncation_retention_ratio=0.8"],
          "not supported with --client=gemini_live",
      ),
      (
          "qwen_omni_rejects_image_detail",
          ["--client=qwen_omni", "--image_detail=low"],
          "not supported with --client=qwen_omni",
      ),
      (
          "gemini_interactions_rejects_proactive_video",
          ["--client=gemini_interactions", "--proactive_video"],
          "not supported with --client=gemini_interactions",
      ),
      (
          "gemini_interactions_rejects_turn_coverage",
          [
              "--client=gemini_interactions",
              "--turn_coverage=turn_includes_all_input",
          ],
          "not supported with --client=gemini_interactions",
      ),
      (
          "gemini_interactions_rejects_max_image_history",
          ["--client=gemini_interactions", "--max_image_history=10"],
          "not supported with --client=gemini_interactions",
      ),
      (
          "gemini_interactions_rejects_image_detail",
          ["--client=gemini_interactions", "--image_detail=low"],
          "not supported with --client=gemini_interactions",
      ),
      (
          "gemini_interactions_rejects_truncation_retention_ratio",
          ["--client=gemini_interactions", "--truncation_retention_ratio=0.8"],
          "not supported with --client=gemini_interactions",
      ),
      (
          "gemini_interactions_rejects_input_transcription_model",
          [
              "--client=gemini_interactions",
              "--input_transcription_model=whisper-1",
          ],
          "not supported with --client=gemini_interactions",
      ),
      (
          "gemini_interactions_rejects_blank_base_url",
          ["--client=gemini_interactions", "--base_url=   "],
          "base_url must not be empty",
      ),
      (
          "gemini_interactions_rejects_bad_thinking",
          [
              "--client=gemini_interactions",
              "--base_url=ws://127.0.0.1:9800/v1beta/interactions/live",
              "--thinking_level=turbo",
          ],
          "Unknown thinking_level",
      ),
      (
          "gemini_interactions_rejects_compact",
          ["--client=gemini_interactions", "--representation_compact=none"],
          "not supported with --client=gemini_interactions",
      ),
      (
          "qwen_omni_rejects_truncation_retention_ratio",
          ["--client=qwen_omni", "--truncation_retention_ratio=0.8"],
          "not supported with --client=qwen_omni",
      ),
  )
  def test_infer_rejects_mismatched_client_flags(
      self, extra_flags: list[str], expected_err: str
  ):
    if (
        "--client=openai_realtime" in extra_flags
        and "not supported" not in expected_err
        and openai_realtime is None
    ):
      self.skipTest("liveav_bench[realtime] not installed")
    if (
        "--client=gemini_interactions" in extra_flags
        and "not supported" not in expected_err
        and gemini_interactions is None
    ):
      self.skipTest("liveav_bench[gemini] not installed")
    if (
        "--client=qwen_omni" in extra_flags
        and "not supported" not in expected_err
        and qwen_omni is None
    ):
      self.skipTest("liveav_bench[realtime] not installed")
    rollouts_dir = os.path.join(self.root, "rollouts")
    code, out, err = self._run(
        "infer",
        f"--tapes_dir={self.tapes_dir}",
        f"--rollouts_dir={rollouts_dir}",
        *extra_flags,
    )
    self.assertEqual((code, out), (1, ""))
    self.assertIn(expected_err, err)

  @absltest.skipIf(gemini_live is None, "liveav_bench[gemini] not installed")
  def test_infer_gemini_live_base_url_wiring(self):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    built: list[Any] = []

    @contextlib.asynccontextmanager
    async def fake_connect(client_self, resume_handle=None):
      del client_self, resume_handle
      yield mock.MagicMock()

    async def fake_run_inference(tapes, out_dir, factory, **kwargs):
      del tapes, out_dir
      built.append(factory())
      res = inference.TapeResult("a", "completed", sessions=1)
      kwargs["on_done"](res)
      return [res]

    with (
        mock.patch.dict(os.environ, {"GEMINI_API_KEY": "gk-test"}, clear=True),
        mock.patch.object(
            gemini_live.GeminiLiveClient, "connect", new=fake_connect
        ),
        mock.patch.object(inference, "run_inference", new=fake_run_inference),
    ):
      code, _, err = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          "--client=gemini_live",
          "--base_url=https://proxy.example.test/v1",
      )
    self.assertEqual((code, err), (0, ""))
    self.assertEqual(
        built[0].describe()["base_url"], "https://proxy.example.test/v1"
    )

  @absltest.skipIf(gemini_live is None, "liveav_bench[gemini] not installed")
  def test_infer_gemini_live_proactive_video_and_turn_coverage_wiring(self):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    built: list[Any] = []

    @contextlib.asynccontextmanager
    async def fake_connect(client_self, resume_handle=None):
      del client_self, resume_handle
      yield mock.MagicMock()

    async def fake_run_inference(tapes, out_dir, factory, **kwargs):
      del tapes, out_dir
      built.append(factory())
      res = inference.TapeResult("a", "completed", sessions=1)
      kwargs["on_done"](res)
      return [res]

    with (
        mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}, clear=True),
        mock.patch.object(
            gemini_live.GeminiLiveClient, "connect", new=fake_connect
        ),
        mock.patch.object(inference, "run_inference", new=fake_run_inference),
    ):
      code, _, err = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          "--client=gemini_live",
          "--proactive_video",
          "--turn_coverage=turn_includes_all_input",
      )
    self.assertEqual((code, err), (0, ""))
    self.assertTrue(built[0].describe()["proactive_video"])
    self.assertEqual(
        built[0].describe()["turn_coverage"], "turn_includes_all_input"
    )

  @absltest.skipIf(
      openai_realtime is None, "liveav_bench[realtime] not installed"
  )
  def test_infer_openai_realtime_image_detail_and_retention_ratio_wiring(self):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    built: list[Any] = []

    @contextlib.asynccontextmanager
    async def fake_connect(client_self, resume_handle=None):
      del client_self, resume_handle
      yield mock.MagicMock()

    async def fake_run_inference(tapes, out_dir, factory, **kwargs):
      del tapes, out_dir
      built.append(factory())
      res = inference.TapeResult("a", "completed", sessions=1)
      kwargs["on_done"](res)
      return [res]

    with (
        mock.patch.dict(os.environ, clear=True),
        mock.patch.object(
            openai_realtime.OpenAIRealtimeClient, "connect", new=fake_connect
        ),
        mock.patch.object(inference, "run_inference", new=fake_run_inference),
    ):
      code, _, err = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          "--client=openai_realtime",
          "--base_url=ws://127.0.0.1:9600/v1/realtime",
          "--image_detail=low",
          "--truncation_retention_ratio=0.8",
      )
    self.assertEqual((code, err), (0, ""))
    desc = built[0].describe()
    self.assertEqual(desc["image_detail"], "low")
    self.assertEqual(desc["truncation_retention_ratio"], 0.8)

  def test_infer_missing_realtime_extra_prints_install_hint(self):
    rollouts_dir = os.path.join(self.root, "rollouts")
    with mock.patch.object(
        cli.importlib,
        "import_module",
        side_effect=ImportError("No module named 'websockets'"),
    ):
      code, _, err = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          "--client=openai_realtime",
      )
    self.assertEqual(code, 1)
    self.assertIn("liveav_bench[realtime]", err)

  @absltest.skipIf(qwen_omni is None, "liveav_bench[realtime] not installed")
  def test_infer_qwen_omni_cli_wiring(self):
    test_utils.write_tape(self.tapes_dir, "a")
    rollouts_dir = os.path.join(self.root, "rollouts")
    built: list[Any] = []

    @contextlib.asynccontextmanager
    async def fake_connect(client_self, resume_handle=None):
      del client_self, resume_handle
      yield mock.MagicMock()

    async def fake_run_inference(tapes, out_dir, factory, **kwargs):
      del tapes, out_dir
      built.append(factory())
      res = inference.TapeResult("a", "completed", sessions=1)
      kwargs["on_done"](res)
      return [res]

    with (
        mock.patch.dict(os.environ, clear=True),
        mock.patch.object(
            qwen_omni.QwenOmniClient, "connect", new=fake_connect
        ),
        mock.patch.object(inference, "run_inference", new=fake_run_inference),
    ):
      code, _, err = self._run(
          "infer",
          f"--tapes_dir={self.tapes_dir}",
          f"--rollouts_dir={rollouts_dir}",
          "--client=qwen_omni",
          "--base_url=ws://127.0.0.1:9700/api-ws/v1/realtime",
          "--representation_compact=none",
      )

    self.assertEqual((code, err), (0, ""))
    self.assertEqual(
        built[0].describe(),
        {
            "client": "qwen_omni",
            "model": qwen_omni.DEFAULT_MODEL,
            "base_url": "ws://127.0.0.1:9700/api-ws/v1/realtime",
            "system_instruction": None,
            "voice": None,
            "representation_compact": "none",
        },
    )

  def test_redact_secret_scrubs_openai_dashscope_and_url_credentials(self):
    with mock.patch.dict(
        os.environ,
        {
            "OPENAI_API_KEY": "sk-secret-openai",
            "DASHSCOPE_API_KEY": "ds-secret-qwen",
        },
        clear=True,
    ):
      redacted = cli._redact_secret(
          "failed ws://user:pw@host/v1?token=tok1&api_key=ak2"
          " sk-secret-openai ds-secret-qwen"
      )
    self.assertEqual(
        redacted,
        "failed ws://[REDACTED]@host/v1?token=[REDACTED]&api_key=[REDACTED]"
        " [REDACTED] [REDACTED]",
    )


if __name__ == "__main__":
  absltest.main()
