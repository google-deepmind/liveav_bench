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

"""Tests for `transcription` (`EventsTranscriber`, `GeminiTranscriber`)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import audio_io
from liveav_bench import rollout_io
from liveav_bench import schemas
from liveav_bench import test_utils
from liveav_bench import transcription
from liveav_bench import validation

# pylint: disable=g-import-not-at-top
try:
  from google import genai
  from google.genai import errors as genai_errors
  from google.genai import types

  _HAS_GENAI = True
except ImportError:
  genai = cast(Any, None)
  genai_errors = cast(Any, None)
  types = cast(Any, None)
  _HAS_GENAI = False
# pylint: enable=g-import-not-at-top

_SAMPLE_RATE = 24000
_BYTES_PER_SEC = _SAMPLE_RATE * 2


def _write_silent_wav(path: str, duration_s: float = 1.0) -> None:
  os.makedirs(os.path.dirname(path), exist_ok=True)
  audio_io.write_pcm16(
      path, bytes(round(duration_s * _SAMPLE_RATE) * 2), _SAMPLE_RATE
  )


def _write_voiced_wav(path: str, duration_s: float = 3.0) -> None:
  os.makedirs(os.path.dirname(path), exist_ok=True)
  pcm = test_utils.user_audio(test_utils.expectations())
  audio_io.write_pcm16(
      path, pcm[: round(duration_s * _SAMPLE_RATE) * 2], _SAMPLE_RATE
  )


def _write_events(rollout_dir: str, events: list[dict[str, Any]]) -> None:
  os.makedirs(rollout_dir, exist_ok=True)
  path = os.path.join(rollout_dir, schemas.EVENTS_FILENAME)
  with open(path, "wt", encoding="utf-8") as f:
    for event in events:
      f.write(json.dumps(event) + "\n")


def _make_fake_client(
    *,
    get_side_effect: Any = None,
    generate_side_effect: Any = None,
    generate_return_value: Any = None,
) -> mock.MagicMock:
  client = mock.MagicMock()
  if get_side_effect is not None:
    client.models.get.side_effect = get_side_effect
  client.aio.models.generate_content = mock.AsyncMock(
      side_effect=generate_side_effect,
      return_value=generate_return_value,
  )
  return client


class _FakeTranscriber(transcription.Transcriber):
  """Deterministic test transcriber with optional per-tape errors."""

  name = "fake"

  def __init__(
      self,
      *,
      words: tuple[schemas.Word, ...] = (
          schemas.Word(text="hello", start_s=0.2, end_s=0.6),
      ),
      fail_tapes: dict[str, Exception] | None = None,
      preflight_error: Exception | None = None,
  ):
    self._words = words
    self._fail_tapes = fail_tapes or {}
    self._preflight_error = preflight_error
    self.calls: list[str] = []

  def preflight(self) -> None:
    if self._preflight_error is not None:
      raise self._preflight_error

  async def transcribe(
      self, wav_path: str, rollout_dir: str
  ) -> schemas.Transcript:
    del wav_path
    tape_id = os.path.basename(rollout_dir)
    self.calls.append(tape_id)
    await asyncio.sleep(0)
    if tape_id in self._fail_tapes:
      raise self._fail_tapes[tape_id]
    return schemas.Transcript.from_words(self._words)


class EventsTranscriberTest(absltest.TestCase):

  def test_transcribes_from_events_and_wav_sample_rate(self):
    root = self.create_tempdir().full_path
    rollout_dir = os.path.join(root, "tape_01")
    wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
    _write_voiced_wav(wav_path, duration_s=3.0)
    _write_events(
        rollout_dir,
        [
            {
                "t_sec": 1.0,
                "type": "audio",
                "play_at_s": 1.0,
                "bytes": _BYTES_PER_SEC,
            },
            {"t_sec": 1.1, "type": "output_transcript", "text": "Yes indeed"},
            {"t_sec": 2.0, "type": "turn_complete"},
        ],
    )

    tx = asyncio.run(
        transcription.EventsTranscriber().transcribe(wav_path, rollout_dir)
    )

    self.assertEqual(tx.text, "Yes indeed")
    self.assertLen(tx.words, 2)

  def test_returns_empty_transcript_when_wav_silent_and_events_absent(self):
    root = self.create_tempdir().full_path
    rollout_dir = os.path.join(root, "tape_silent")
    wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
    _write_silent_wav(wav_path, duration_s=1.0)

    tx = asyncio.run(
        transcription.EventsTranscriber().transcribe(wav_path, rollout_dir)
    )

    self.assertEqual(tx, schemas.Transcript(text="", words=()))

  def test_returns_empty_transcript_when_wav_silent_and_events_lack_text(self):
    root = self.create_tempdir().full_path
    rollout_dir = os.path.join(root, "tape_silent_events")
    wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
    _write_silent_wav(wav_path, duration_s=1.0)
    _write_events(rollout_dir, [{"t_sec": 0.0, "type": "session_start"}])

    tx = asyncio.run(
        transcription.EventsTranscriber().transcribe(wav_path, rollout_dir)
    )

    self.assertEqual(tx, schemas.Transcript(text="", words=()))

  def test_raises_value_error_when_voiced_wav_events_lack_output_transcript(
      self,
  ):
    root = self.create_tempdir().full_path
    rollout_dir = os.path.join(root, "tape_audio_only")
    wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
    _write_voiced_wav(wav_path, duration_s=3.0)
    _write_events(
        rollout_dir,
        [
            {"t_sec": 0.0, "type": "session_start"},
            {"t_sec": 1.0, "type": "audio", "bytes": _BYTES_PER_SEC},
        ],
    )

    with self.assertRaisesRegex(ValueError, "output_transcript"):
      asyncio.run(
          transcription.EventsTranscriber().transcribe(wav_path, rollout_dir)
      )

  def test_rejects_voiced_full_duplex_rollout(self):
    root = self.create_tempdir().full_path
    rollout_dir = os.path.join(root, "tape_fd")
    wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
    _write_voiced_wav(wav_path, duration_s=2.0)
    _write_events(
        rollout_dir,
        [{"t_sec": 0.5, "type": "output_transcript", "text": "Hello"}],
    )
    test_utils.write_json(
        os.path.join(rollout_dir, schemas.ROLLOUT_FILENAME),
        {"format_version": 1, "client": {"full_duplex": True}},
    )
    with self.assertRaisesRegex(ValueError, "--backend=gemini"):
      asyncio.run(
          transcription.EventsTranscriber().transcribe(wav_path, rollout_dir)
      )

  def test_raises_file_not_found_when_voiced_wav_lacks_events(self):
    root = self.create_tempdir().full_path
    rollout_dir = os.path.join(root, "tape_no_events")
    wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
    _write_voiced_wav(wav_path, duration_s=3.0)

    with self.assertRaises(FileNotFoundError):
      asyncio.run(
          transcription.EventsTranscriber().transcribe(wav_path, rollout_dir)
      )


@absltest.skipUnless(_HAS_GENAI, "google-genai not installed")
class GeminiTranscriberTest(parameterized.TestCase):

  def test_missing_google_genai_raises_helpful_value_error(self):
    with mock.patch.dict(sys.modules, {"google.genai": None}):
      with self.assertRaisesRegex(ValueError, r"liveav_bench\[gemini\]"):
        transcription.GeminiTranscriber(api_key="test-key")

  @parameterized.named_parameters(
      ("empty_model", {"model": "   ", "api_key": "k"}),
      ("non_positive_timeout", {"request_timeout_s": 0.0, "api_key": "k"}),
      ("zero_attempts", {"max_attempts": 0, "api_key": "k"}),
      ("missing_api_key", {"api_key": None}),
  )
  def test_init_validates_arguments(self, kwargs: dict[str, Any]):
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    }
    with mock.patch.dict(os.environ, clean_env, clear=True):
      with self.assertRaises(ValueError):
        transcription.GeminiTranscriber(**kwargs)

  @parameterized.named_parameters(
      (
          "defaults_v1beta_without_base_url",
          None,
          None,
          {"api_version": "v1beta"},
      ),
      (
          "defaults_v1beta_with_base_url",
          "https://example.invalid/v1beta",
          "  ",
          {
              "base_url": "https://example.invalid/v1beta",
              "api_version": "v1beta",
          },
      ),
      (
          "respects_env_api_version_without_base_url",
          None,
          "v1alpha",
          None,
      ),
      (
          "respects_env_api_version_with_base_url",
          "https://example.invalid",
          "v1alpha",
          {"base_url": "https://example.invalid"},
      ),
  )
  def test_http_options_defaults_v1beta_and_respects_env_api_version(
      self,
      base_url: str | None,
      env_api_version: str | None,
      expected_http_options: dict[str, str] | None,
  ):
    env = {
        k: v for k, v in os.environ.items() if k != "GOOGLE_GENAI_API_VERSION"
    }
    if env_api_version is not None:
      env["GOOGLE_GENAI_API_VERSION"] = env_api_version
    fake_client = _make_fake_client()
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(
            genai, "Client", autospec=True, return_value=fake_client
        ) as client_ctor,
    ):
      transcription.GeminiTranscriber(api_key="test-key", base_url=base_url)
    client_ctor.assert_called_once_with(
        api_key="test-key",
        vertexai=False,
        http_options=expected_http_options,
    )

  def test_preflight_checks_model_via_client(self):
    fake_client = _make_fake_client()
    transcriber = transcription.GeminiTranscriber(
        model="gemini-custom", api_key="secret", client=fake_client
    )

    transcriber.preflight()

    fake_client.models.get.assert_called_once_with(model="gemini-custom")

  def test_preflight_retries_once_on_transient_error(self):
    fake_client = _make_fake_client(
        get_side_effect=[
            genai_errors.ServerError(503, "busy"),
            mock.MagicMock(),
        ]
    )
    transcriber = transcription.GeminiTranscriber(
        api_key="secret", client=fake_client
    )

    with mock.patch.object(transcription.time, "sleep") as sleep_mock:
      transcriber.preflight()

    self.assertEqual(fake_client.models.get.call_count, 2)
    sleep_mock.assert_called_once_with(transcription.RETRY_BASE_DELAY_S)

  @parameterized.parameters(401, 403, 404)
  def test_preflight_fast_fails_on_non_retryable_client_error(
      self, status_code: int
  ):
    secret = "preflight-secret-key"
    fake_client = _make_fake_client(
        get_side_effect=genai_errors.ClientError(
            status_code, f"denied for {secret}"
        )
    )
    transcriber = transcription.GeminiTranscriber(
        api_key=secret, client=fake_client
    )

    with mock.patch.object(transcription.time, "sleep") as sleep_mock:
      with self.assertRaises(transcription.TranscriberConfigError) as ctx:
        transcriber.preflight()

    self.assertEqual(fake_client.models.get.call_count, 1)
    sleep_mock.assert_not_called()
    self.assertNotIn(secret, str(ctx.exception))

  def test_skips_silent_wav_without_calling_api(self):
    root = self.create_tempdir().full_path
    rollout_dir = os.path.join(root, "silent")
    wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
    _write_silent_wav(wav_path, duration_s=1.0)

    fake_client = _make_fake_client()
    transcriber = transcription.GeminiTranscriber(
        api_key="secret-key", client=fake_client
    )
    tx = asyncio.run(transcriber.transcribe(wav_path, rollout_dir))

    self.assertEqual(tx, schemas.Transcript(text="", words=()))
    fake_client.aio.models.generate_content.assert_not_awaited()

  def test_sends_wav_bytes_via_part_from_bytes_and_parses_response(self):
    root = self.create_tempdir().full_path
    rollout_dir = os.path.join(root, "voiced")
    wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
    _write_voiced_wav(wav_path, duration_s=3.0)
    with open(wav_path, "rb") as f:
      expected_bytes = f.read()

    payload = {
        "text": "Green string",
        "words": [
            {"text": "Green", "start_s": 1.0, "end_s": 1.3},
            {"text": "string", "start_s": 1.35, "end_s": 1.8},
        ],
    }
    fake_client = _make_fake_client(
        generate_return_value=mock.MagicMock(text=json.dumps(payload))
    )
    transcriber = transcription.GeminiTranscriber(
        api_key="secret-key", client=fake_client
    )

    with mock.patch.object(
        types.Part, "from_bytes", wraps=types.Part.from_bytes
    ) as part_spy:
      tx = asyncio.run(transcriber.transcribe(wav_path, rollout_dir))

    part_spy.assert_called_once_with(data=expected_bytes, mime_type="audio/wav")
    call_kwargs = fake_client.aio.models.generate_content.call_args.kwargs
    self.assertIsNone(call_kwargs["config"].temperature)
    self.assertEqual(tx.text, "Green string")
    self.assertEqual(
        tx.words,
        (
            schemas.Word(text="Green", start_s=1.0, end_s=1.3),
            schemas.Word(text="string", start_s=1.35, end_s=1.8),
        ),
    )

  def test_extracts_fenced_json_after_thought_block_and_splits_multiword(self):
    root = self.create_tempdir().full_path
    rollout_dir = os.path.join(root, "fenced")
    wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
    _write_voiced_wav(wav_path, duration_s=3.0)

    wrapped = (
        "<thought>Listening carefully to timestamps.</thought>\n"
        "```json\n"
        '{"text": "hi there", "words": [{"text": "hi there", "start_s": 1.0,'
        ' "end_s": 1.8}]}\n'
        "```"
    )
    fake_client = _make_fake_client(
        generate_return_value=mock.MagicMock(text=wrapped)
    )
    transcriber = transcription.GeminiTranscriber(
        api_key="secret-key", client=fake_client
    )

    tx = asyncio.run(transcriber.transcribe(wav_path, rollout_dir))

    self.assertEqual(tx.text, "hi there")
    self.assertEqual(
        tx.words,
        (
            schemas.Word(text="hi", start_s=1.0, end_s=1.2),
            schemas.Word(text="there", start_s=1.3, end_s=1.8),
        ),
    )

  @parameterized.named_parameters(
      ("rate_limit_429", lambda: genai_errors.ClientError(429, "rate limited")),
      ("server_503", lambda: genai_errors.ServerError(503, "unavailable")),
      ("timeout", lambda: asyncio.TimeoutError("timed out")),
      ("malformed_json", lambda: mock.MagicMock(text="not json")),
  )
  def test_retries_transient_failures_with_backoff_and_succeeds(
      self, failure_factory: Any
  ):
    failure = failure_factory()
    root = self.create_tempdir().full_path
    rollout_dir = os.path.join(root, "retry")
    wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
    _write_voiced_wav(wav_path, duration_s=3.0)

    good_resp = mock.MagicMock(
        text=json.dumps({
            "text": "Done",
            "words": [{"text": "Done", "start_s": 1.0, "end_s": 1.4}],
        })
    )
    outcomes = [failure, failure, good_resp]

    async def fake_generate(**kwargs: Any) -> Any:
      del kwargs
      item = outcomes.pop(0)
      if isinstance(item, BaseException):
        raise item
      return item

    fake_client = _make_fake_client(generate_side_effect=fake_generate)
    transcriber = transcription.GeminiTranscriber(
        api_key="secret-key", client=fake_client
    )
    sleep_mock = mock.AsyncMock()
    with mock.patch.object(transcription.asyncio, "sleep", new=sleep_mock):
      tx = asyncio.run(transcriber.transcribe(wav_path, rollout_dir))

    self.assertEqual(tx.text, "Done")
    self.assertEqual(fake_client.aio.models.generate_content.await_count, 3)
    self.assertEqual(
        [call.args[0] for call in sleep_mock.await_args_list],
        [1.0, 2.0],
    )

  @parameterized.parameters(400, 401, 403, 404)
  def test_fast_fails_without_retrying_on_non_retryable_http_errors(
      self, status_code: int
  ):
    root = self.create_tempdir().full_path
    rollout_dir = os.path.join(root, "auth_fail")
    wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
    _write_voiced_wav(wav_path, duration_s=3.0)

    secret = "super-secret-api-key-123"
    err = genai_errors.ClientError(status_code, f"bad request for {secret}")
    fake_client = _make_fake_client(generate_side_effect=err)
    transcriber = transcription.GeminiTranscriber(
        api_key=secret, client=fake_client
    )
    sleep_mock = mock.AsyncMock()
    with mock.patch.object(transcription.asyncio, "sleep", new=sleep_mock):
      with self.assertRaises(transcription.TranscriberConfigError) as ctx:
        asyncio.run(transcriber.transcribe(wav_path, rollout_dir))

    self.assertEqual(fake_client.aio.models.generate_content.await_count, 1)
    sleep_mock.assert_not_awaited()
    self.assertNotIn(secret, str(ctx.exception))

  def test_exhausting_retries_raises_runtime_error_and_redacts_api_key(self):
    root = self.create_tempdir().full_path
    rollout_dir = os.path.join(root, "exhaust")
    wav_path = os.path.join(rollout_dir, schemas.OUTPUT_AUDIO_FILENAME)
    _write_voiced_wav(wav_path, duration_s=3.0)

    secret = "super-secret-api-key-999"
    err = genai_errors.ServerError(500, f"server exploded key={secret}")
    fake_client = _make_fake_client(generate_side_effect=err)
    transcriber = transcription.GeminiTranscriber(
        api_key=secret, client=fake_client
    )
    sleep_mock = mock.AsyncMock()
    with mock.patch.object(transcription.asyncio, "sleep", new=sleep_mock):
      with self.assertRaises(RuntimeError) as ctx:
        asyncio.run(transcriber.transcribe(wav_path, rollout_dir))

    self.assertEqual(
        fake_client.aio.models.generate_content.await_count,
        transcription.MAX_ATTEMPTS,
    )
    self.assertEqual(sleep_mock.await_count, transcription.MAX_ATTEMPTS - 1)
    self.assertNotIn(secret, str(ctx.exception))


class TranscribeRolloutsTest(absltest.TestCase):

  def test_rejects_duplicate_tape_ids(self):
    root = self.create_tempdir().full_path
    with self.assertRaises(ValueError):
      asyncio.run(
          transcription.transcribe_rollouts(
              root, ["t1", "t1"], _FakeTranscriber(), num_workers=1
          )
      )

  def test_rejects_non_positive_num_workers(self):
    root = self.create_tempdir().full_path
    with self.assertRaises(ValueError):
      asyncio.run(
          transcription.transcribe_rollouts(
              root, ["t1"], _FakeTranscriber(), num_workers=0
          )
      )

  def test_calls_preflight_before_processing_tapes(self):
    root = self.create_tempdir().full_path
    bad_preflight = _FakeTranscriber(
        preflight_error=transcription.TranscriberConfigError("no creds")
    )

    with self.assertRaisesRegex(transcription.TranscriberConfigError, "creds"):
      asyncio.run(
          transcription.transcribe_rollouts(
              root, ["t1"], bad_preflight, num_workers=1
          )
      )
    self.assertEmpty(bad_preflight.calls)

  def test_aborts_immediately_on_fatal_config_error_in_worker(self):
    root = self.create_tempdir().full_path
    rollouts_dir = os.path.join(root, "rollouts")
    for tid in ("t1", "t2"):
      _write_voiced_wav(
          os.path.join(rollouts_dir, tid, schemas.OUTPUT_AUDIO_FILENAME)
      )
    fake = _FakeTranscriber(
        fail_tapes={"t1": transcription.TranscriberConfigError("invalid key")}
    )

    with self.assertRaises(transcription.TranscriberConfigError):
      asyncio.run(
          transcription.transcribe_rollouts(
              rollouts_dir, ["t1", "t2"], fake, num_workers=1
          )
      )
    self.assertEqual(fake.calls, ["t1"])

  def test_skips_rollout_with_error_json(self):
    root = self.create_tempdir().full_path
    rollouts_dir = os.path.join(root, "rollouts")
    err_dir = os.path.join(rollouts_dir, "t_err")
    _write_voiced_wav(os.path.join(err_dir, schemas.OUTPUT_AUDIO_FILENAME))
    test_utils.write_json(
        os.path.join(err_dir, schemas.ERROR_FILENAME),
        {"format_version": 1, "tape_id": "t_err", "error": "boom"},
    )
    fake = _FakeTranscriber()

    results = asyncio.run(
        transcription.transcribe_rollouts(rollouts_dir, ["t_err"], fake)
    )

    self.assertEqual(
        results,
        [transcription.TranscribeResult(tape_id="t_err", status="skipped")],
    )
    self.assertEmpty(fake.calls)

  def test_skips_rollout_missing_output_wav(self):
    root = self.create_tempdir().full_path
    rollouts_dir = os.path.join(root, "rollouts")
    os.makedirs(os.path.join(rollouts_dir, "t_missing"), exist_ok=True)
    fake = _FakeTranscriber()

    results = asyncio.run(
        transcription.transcribe_rollouts(rollouts_dir, ["t_missing"], fake)
    )

    self.assertEqual(
        results,
        [transcription.TranscribeResult(tape_id="t_missing", status="skipped")],
    )
    self.assertEmpty(fake.calls)

  def test_skip_existing_preserves_valid_cached_transcript(self):
    root = self.create_tempdir().full_path
    rollouts_dir = os.path.join(root, "rollouts")
    cached_dir = os.path.join(rollouts_dir, "t_cached")
    _write_voiced_wav(os.path.join(cached_dir, schemas.OUTPUT_AUDIO_FILENAME))
    cached_tx = schemas.Transcript.from_words([
        schemas.Word(text="cached", start_s=0.1, end_s=0.3),
        schemas.Word(text="words", start_s=0.4, end_s=0.6),
    ])
    rollout_io.write_transcript(
        os.path.join(cached_dir, schemas.TRANSCRIPT_FILENAME), cached_tx
    )
    fake = _FakeTranscriber()

    results = asyncio.run(
        transcription.transcribe_rollouts(
            rollouts_dir, ["t_cached"], fake, skip_existing=True
        )
    )

    self.assertEqual(
        results,
        [
            transcription.TranscribeResult(
                tape_id="t_cached", status="skipped", num_words=2
            )
        ],
    )
    self.assertEmpty(fake.calls)
    self.assertEqual(
        rollout_io.read_transcript(
            os.path.join(cached_dir, schemas.TRANSCRIPT_FILENAME)
        ),
        cached_tx,
    )

  def test_skip_existing_retranscribes_corrupt_cached_transcript(self):
    root = self.create_tempdir().full_path
    rollouts_dir = os.path.join(root, "rollouts")
    corrupt_dir = os.path.join(rollouts_dir, "t_corrupt")
    _write_voiced_wav(os.path.join(corrupt_dir, schemas.OUTPUT_AUDIO_FILENAME))
    test_utils.write_json(
        os.path.join(corrupt_dir, schemas.TRANSCRIPT_FILENAME),
        {
            "format_version": 1,
            "text": "bad",
            "words": [{"text": "bad", "start_s": 5.0, "end_s": 1.0}],
        },
    )
    fake = _FakeTranscriber()

    results = asyncio.run(
        transcription.transcribe_rollouts(
            rollouts_dir, ["t_corrupt"], fake, skip_existing=True
        )
    )

    self.assertEqual(
        results,
        [
            transcription.TranscribeResult(
                tape_id="t_corrupt", status="completed", num_words=1
            )
        ],
    )
    self.assertEqual(fake.calls, ["t_corrupt"])
    self.assertEmpty(validation.rollout_dir_errors(corrupt_dir))

  def test_isolates_per_tape_errors_preserves_order_and_calls_on_done(self):
    root = self.create_tempdir().full_path
    rollouts_dir = os.path.join(root, "rollouts")
    for tid in ("t1", "t2", "t3"):
      _write_voiced_wav(
          os.path.join(rollouts_dir, tid, schemas.OUTPUT_AUDIO_FILENAME)
      )

    fake = _FakeTranscriber(fail_tapes={"t2": RuntimeError("api failure")})
    seen_callbacks: list[transcription.TranscribeResult] = []

    results = asyncio.run(
        transcription.transcribe_rollouts(
            rollouts_dir,
            ["t1", "t2", "t3"],
            fake,
            num_workers=2,
            on_done=seen_callbacks.append,
        )
    )

    self.assertEqual([r.tape_id for r in results], ["t1", "t2", "t3"])
    self.assertEqual(results[0].status, "completed")
    self.assertEqual(results[1].status, "failed")
    self.assertIn("RuntimeError: api failure", results[1].error)
    self.assertEqual(results[2].status, "completed")
    self.assertCountEqual(seen_callbacks, results)


if __name__ == "__main__":
  absltest.main()
