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

"""Tests for the Gemini Live client's message mapping and session handling."""

import asyncio
from collections.abc import Sequence
import contextlib
import json
import os
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import inference
from liveav_bench import media as media_lib
from liveav_bench import schemas
from liveav_bench.clients import base

# pylint: disable=g-import-not-at-top
try:
  from google import genai
  from google.genai import errors as genai_errors
  from google.genai import live as genai_live
  from google.genai import types
  from websockets import datastructures as ws_datastructures
  from websockets import exceptions as ws_exceptions
  from websockets import frames as ws_frames
  from websockets import http11 as ws_http11

  from liveav_bench.clients import gemini_live
except ImportError as _import_err:
  raise unittest.SkipTest(
      f"Optional Gemini Live dependencies not installed: {_import_err}"
  ) from _import_err
# pylint: enable=g-import-not-at-top

_TEST_SPEED = 10.0


def _http_response(status_code: int) -> ws_http11.Response:
  return ws_http11.Response(status_code, "status", ws_datastructures.Headers())


def _make_raw_session(
    turns: Sequence[Sequence[types.LiveServerMessage] | Exception] = (),
    *,
    stay_open: bool = False,
) -> mock.MagicMock:
  """Builds an autospecced `genai_live.AsyncSession` replaying `turns`."""
  raw = mock.create_autospec(genai_live.AsyncSession, instance=True)
  pending = list(turns)

  async def receive():
    if not pending:
      if stay_open:
        await asyncio.Event().wait()
      raise genai_errors.APIError(1000, "OK")
    turn = pending.pop(0)
    if isinstance(turn, Exception):
      raise turn
    for message in turn:
      yield message

  raw.receive.side_effect = receive
  return raw


@contextlib.asynccontextmanager
async def _open_session_with_raw(
    raw_session: mock.MagicMock, *, resume_handle: str | None = None
):
  """Opens a `GeminiLiveClient` session backed by `raw_session`."""

  @contextlib.asynccontextmanager
  async def fake_connect(*, model: str, config: types.LiveConnectConfig):
    del model, config
    yield raw_session

  client = gemini_live.GeminiLiveClient(api_key="test-key")
  with mock.patch.object(client._client.aio.live, "connect", new=fake_connect):
    async with client.connect(resume_handle=resume_handle) as session:
      yield session


class EventsFromMessageTest(parameterized.TestCase):

  def test_one_message_maps_audio_and_transcripts_in_order(self):
    message = types.LiveServerMessage(
        server_content=types.LiveServerContent(
            input_transcription=types.Transcription(text="What color is it?"),
            output_transcription=types.Transcription(text="It's green"),
            model_turn=types.Content(
                parts=[
                    types.Part(text="ignored thought"),
                    types.Part(
                        inline_data=types.Blob(data=b"", mime_type="audio/pcm")
                    ),
                    types.Part(
                        inline_data=types.Blob(
                            data=b"\xff\xd8", mime_type="image/jpeg"
                        )
                    ),
                    types.Part(inline_data=types.Blob(data=b"\x01\x00")),
                    types.Part(
                        inline_data=types.Blob(
                            data=b"\x02\x00", mime_type="audio/pcm;rate=24000"
                        )
                    ),
                ]
            ),
            turn_complete=True,
        )
    )

    events = list(gemini_live.events_from_message(message))

    self.assertEqual(
        events,
        [
            base.ServerEvent(base.INPUT_TRANSCRIPT, text="What color is it?"),
            base.ServerEvent(base.OUTPUT_TRANSCRIPT, text="It's green"),
            base.ServerEvent(base.AUDIO, audio=b"\x01\x00"),
            base.ServerEvent(base.AUDIO, audio=b"\x02\x00"),
            base.ServerEvent(base.TURN_COMPLETE),
        ],
    )

  def test_interruption_go_away_and_resumption(self):
    message = types.LiveServerMessage(
        server_content=types.LiveServerContent(
            input_transcription=types.Transcription(text=""),
            output_transcription=types.Transcription(text=""),
            interrupted=True,
        ),
        session_resumption_update=types.LiveServerSessionResumptionUpdate(
            new_handle="h2", resumable=True
        ),
        go_away=types.LiveServerGoAway(time_left="10s"),
    )

    events = list(gemini_live.events_from_message(message))

    self.assertEqual(
        events,
        [
            base.ServerEvent(base.RESUMPTION_HANDLE, text="h2"),
            base.ServerEvent(base.INTERRUPTED),
            base.ServerEvent(base.GO_AWAY),
        ],
    )

  @parameterized.named_parameters(
      ("pcm_with_rate", "audio/pcm;rate=24000"),
      ("l16_case_and_spaces", " AUDIO/L16 ; channels=1 ; RATE = 24000 "),
      ("pcm_without_params", "audio/pcm"),
      ("unset_mime", None),
  )
  def test_accepted_pcm_mime_types_yield_audio(self, mime_type: str | None):
    message = types.LiveServerMessage(
        server_content=types.LiveServerContent(
            model_turn=types.Content(
                parts=[
                    types.Part(
                        inline_data=types.Blob(
                            data=b"\x01\x00", mime_type=mime_type
                        )
                    )
                ]
            )
        )
    )

    self.assertEqual(
        list(gemini_live.events_from_message(message)),
        [base.ServerEvent(base.AUDIO, audio=b"\x01\x00")],
    )

  @parameterized.named_parameters(
      ("wrong_rate", "audio/pcm;rate=16000", "16000 Hz.*expected 24000 Hz"),
      (
          "spaced_wrong_rate",
          "audio/pcm; rate = 48000",
          "48000 Hz.*expected 24000 Hz",
      ),
      ("invalid_rate", "audio/pcm;rate=fast", "Invalid audio sample rate"),
      ("empty_rate", "audio/pcm;rate=", "Invalid audio sample rate"),
      ("non_pcm_audio", "audio/mp3", "Unsupported audio MIME type"),
  )
  def test_unsupported_audio_mime_or_sample_rate_raises_value_error(
      self, mime_type: str, error_regex: str
  ):
    message = types.LiveServerMessage(
        server_content=types.LiveServerContent(
            model_turn=types.Content(
                parts=[
                    types.Part(
                        inline_data=types.Blob(
                            data=b"\x01\x00", mime_type=mime_type
                        )
                    )
                ]
            )
        )
    )

    with self.assertRaisesRegex(ValueError, error_regex):
      list(gemini_live.events_from_message(message))

  @parameterized.named_parameters(
      ("empty_message", types.LiveServerMessage()),
      (
          "empty_model_turn",
          types.LiveServerMessage(
              server_content=types.LiveServerContent(model_turn=types.Content())
          ),
      ),
      (
          "not_resumable",
          types.LiveServerMessage(
              session_resumption_update=types.LiveServerSessionResumptionUpdate(
                  new_handle="h3", resumable=False
              )
          ),
      ),
      (
          "empty_handle",
          types.LiveServerMessage(
              session_resumption_update=types.LiveServerSessionResumptionUpdate(
                  new_handle="", resumable=True
              )
          ),
      ),
  )
  def test_non_resumable_or_empty_updates_are_ignored(self, message):
    self.assertEmpty(list(gemini_live.events_from_message(message)))

  def test_usage_metadata_emitted_before_turn_complete_with_reasoning_folded(
      self,
  ):
    # Matches live Gemini Live wire payloads where thoughts_token_count is
    # reported separately from response_token_count and total_token_count, and
    # video frames appear under modality IMAGE.
    message = types.LiveServerMessage(
        server_content=types.LiveServerContent(turn_complete=True),
        usage_metadata=types.UsageMetadata(
            prompt_token_count=1025,
            response_token_count=115,
            total_token_count=1140,
            thoughts_token_count=67,
            prompt_tokens_details=[
                types.ModalityTokenCount(
                    modality=types.MediaModality.TEXT, token_count=394
                ),
                types.ModalityTokenCount(
                    modality=types.MediaModality.AUDIO, token_count=315
                ),
                types.ModalityTokenCount(
                    modality=types.MediaModality.IMAGE, token_count=273
                ),
            ],
            response_tokens_details=[
                types.ModalityTokenCount(
                    modality=types.MediaModality.AUDIO, token_count=115
                ),
            ],
        ),
    )

    events = list(
        gemini_live.events_from_message(message, model="gemini-3.8-live")
    )

    self.assertEqual(
        events,
        [
            base.ServerEvent(
                base.USAGE,
                data={
                    "provider": "gemini",
                    "cumulative": False,
                    "model": "gemini-3.8-live",
                    "input_tokens": 1025,
                    "output_tokens": 182,
                    "total_tokens": 1207,
                    "output_reasoning_tokens": 67,
                    "input_text_tokens": 394,
                    "input_audio_tokens": 315,
                    "input_image_tokens": 273,
                    "output_audio_tokens": 115,
                },
            ),
            base.ServerEvent(base.TURN_COMPLETE),
        ],
    )

  def test_usage_metadata_emitted_before_interrupted(self):
    message = types.LiveServerMessage(
        server_content=types.LiveServerContent(interrupted=True),
        usage_metadata=types.UsageMetadata(prompt_token_count=10),
    )
    self.assertEqual(
        [ev.kind for ev in gemini_live.events_from_message(message)],
        [base.USAGE, base.INTERRUPTED],
    )

  def test_usage_metadata_with_cached_details_and_empty_usage_ignored(self):
    self.assertEmpty(
        list(
            gemini_live.events_from_message(
                types.LiveServerMessage(usage_metadata=types.UsageMetadata())
            )
        )
    )
    msg = types.LiveServerMessage(
        usage_metadata=types.UsageMetadata(
            prompt_token_count=500,
            cached_content_token_count=300,
            response_token_count=50,
            total_token_count=550,
            cache_tokens_details=[
                types.ModalityTokenCount(
                    modality=types.MediaModality.VIDEO, token_count=200
                ),
                types.ModalityTokenCount(
                    modality=types.MediaModality.AUDIO, token_count=100
                ),
            ],
        )
    )
    self.assertEqual(
        list(gemini_live.events_from_message(msg)),
        [
            base.ServerEvent(
                base.USAGE,
                data={
                    "provider": "gemini",
                    "cumulative": False,
                    "input_tokens": 500,
                    "output_tokens": 50,
                    "cached_input_tokens": 300,
                    "total_tokens": 550,
                    "cached_input_video_tokens": 200,
                    "cached_input_audio_tokens": 100,
                },
            )
        ],
    )

  def test_usage_metadata_thoughts_only_and_pre_included_total(self):
    thinking_only = types.LiveServerMessage(
        usage_metadata=types.UsageMetadata(
            prompt_token_count=100,
            thoughts_token_count=50,
            total_token_count=100,
        )
    )
    events1 = list(gemini_live.events_from_message(thinking_only))
    self.assertLen(events1, 1)
    data1 = events1[0].data
    assert data1 is not None
    self.assertEqual(data1["output_tokens"], 50)
    self.assertEqual(data1["total_tokens"], 150)

    already_included = types.LiveServerMessage(
        usage_metadata=types.UsageMetadata(
            prompt_token_count=100,
            response_token_count=20,
            thoughts_token_count=30,
            total_token_count=150,
        )
    )
    events2 = list(gemini_live.events_from_message(already_included))
    self.assertLen(events2, 1)
    data2 = events2[0].data
    assert data2 is not None
    self.assertEqual(data2["output_tokens"], 50)
    self.assertEqual(data2["total_tokens"], 150)


class LiveConfigTest(parameterized.TestCase):

  def test_defaults_for_long_audio_visual_tapes(self):
    with mock.patch.object(genai, "Client", wraps=genai.Client) as spy_client:
      client = gemini_live.GeminiLiveClient(
          api_key="test-key", http_options={"base_url": "https://example.test"}
      )
    spy_client.assert_called_once_with(
        api_key="test-key",
        vertexai=False,
        http_options={
            "base_url": "https://example.test",
            "api_version": "v1beta",
        },
    )

    config = client.live_config(resume_handle="h1").model_dump(
        exclude_none=True
    )

    self.assertEqual(
        config,
        {
            "response_modalities": [types.Modality.AUDIO],
            "input_audio_transcription": {},
            "output_audio_transcription": {},
            "context_window_compression": {"sliding_window": {}},
            "session_resumption": {"handle": "h1"},
        },
    )
    self.assertEqual(
        client.describe(),
        {
            "client": "gemini_live",
            "model": gemini_live.DEFAULT_MODEL,
            "system_instruction": None,
            "thinking_level": None,
            "context_window_compression": "sliding_window",
            "session_resumption": True,
            "base_url": "https://example.test",
        },
    )
    self.assertEqual(client.output_sample_rate, 24000)
    self.assertTrue(client.supports_video)

  def test_describe_redacts_http_options_base_url_and_omits_when_unset(self):
    opts = types.HttpOptions(
        base_url="https://user:pw@proxy.example.test:8443/v1?key=secret#frag"
    )
    with_url = gemini_live.GeminiLiveClient(api_key="k", http_options=opts)
    without_url = gemini_live.GeminiLiveClient(api_key="k")
    self.assertEqual(
        with_url.describe()["base_url"],
        "https://proxy.example.test:8443/v1",
    )
    self.assertNotIn("base_url", without_url.describe())

  @parameterized.named_parameters(
      ("minimal", "minimal", "MINIMAL"),
      ("low_upper", "LOW", "LOW"),
      ("medium", "medium", "MEDIUM"),
      ("high", "high", "HIGH"),
  )
  def test_optional_settings_normalize_thinking_level(
      self, raw_level: str, expected_dump: str
  ):
    client = gemini_live.GeminiLiveClient(
        "gemini-3.8-live-extended-thinking",
        api_key="test-key",
        system_instruction="Be brief.",
        thinking_level=raw_level,
    )

    config = client.live_config(resume_handle=None).model_dump(
        exclude_none=True
    )

    self.assertEqual(
        config["thinking_config"], {"thinking_level": expected_dump}
    )
    self.assertEqual(
        config["system_instruction"], {"parts": [{"text": "Be brief."}]}
    )
    self.assertEqual(
        client.describe(),
        {
            "client": "gemini_live",
            "model": "gemini-3.8-live-extended-thinking",
            "system_instruction": "Be brief.",
            "thinking_level": raw_level.lower(),
            "context_window_compression": "sliding_window",
            "session_resumption": True,
        },
    )

  def test_empty_system_instruction_normalizes_to_none(self):
    client = gemini_live.GeminiLiveClient(
        api_key="test-key", system_instruction=""
    )

    config = client.live_config(resume_handle=None).model_dump(
        exclude_none=True
    )

    self.assertNotIn("system_instruction", config)
    self.assertIsNone(client.describe()["system_instruction"])

  @parameterized.named_parameters(
      ("empty_model", "", None, "model must not be empty"),
      ("whitespace_model", "   ", None, "model must not be empty"),
      ("empty_thinking_level", "gemini-3.8-live", "", "Unknown thinking_level"),
      (
          "unknown_thinking_level",
          "gemini-3.8-live",
          "bogus",
          "Unknown thinking_level 'bogus'",
      ),
  )
  def test_invalid_model_or_thinking_level_raises_value_error(
      self, model: str, thinking_level: str | None, error_substring: str
  ):
    with self.assertRaisesRegex(ValueError, error_substring):
      gemini_live.GeminiLiveClient(
          model, api_key="test-key", thinking_level=thinking_level
      )

  def test_proactive_video_and_turn_coverage_config_and_describe(self):
    client = gemini_live.GeminiLiveClient(
        "gemini-4-live",
        api_key="test-key",
        thinking_level="medium",
        proactive_video=True,
        turn_coverage="turn_includes_all_input",
    )
    config = client.live_config(resume_handle=None).model_dump(
        exclude_none=True
    )
    self.assertEqual(
        config["proactivity"],
        {"proactive_audio": True, "proactive_video": True},
    )
    self.assertEqual(
        config["realtime_input_config"],
        {"turn_coverage": "TURN_INCLUDES_ALL_INPUT"},
    )
    desc = client.describe()
    self.assertTrue(desc["proactive_video"])
    self.assertEqual(desc["turn_coverage"], "turn_includes_all_input")

  def test_http_options_defaults_and_preserves_api_version(self):
    caller_dict: types.HttpOptionsDict = {"base_url": "https://example.test"}
    with mock.patch.object(genai, "Client") as mock_genai:
      gemini_live.GeminiLiveClient(api_key="k", http_options=caller_dict)
    self.assertEqual(caller_dict, {"base_url": "https://example.test"})
    self.assertEqual(
        mock_genai.call_args.kwargs["http_options"],
        {"base_url": "https://example.test", "api_version": "v1beta"},
    )

    with mock.patch.object(genai, "Client") as mock_genai:
      gemini_live.GeminiLiveClient(
          api_key="k",
          http_options={
              "base_url": "https://example.test",
              "api_version": "v1alpha",
          },
      )
    self.assertEqual(
        mock_genai.call_args.kwargs["http_options"],
        {"base_url": "https://example.test", "api_version": "v1alpha"},
    )

    caller_opts = types.HttpOptions(base_url="https://example.test")
    with mock.patch.object(genai, "Client") as mock_genai:
      gemini_live.GeminiLiveClient(api_key="k", http_options=caller_opts)
    self.assertIsNone(caller_opts.api_version)
    self.assertEqual(
        mock_genai.call_args.kwargs["http_options"].api_version, "v1beta"
    )

    explicit_opts = types.HttpOptions(api_version="v1alpha")
    with mock.patch.object(genai, "Client") as mock_genai:
      gemini_live.GeminiLiveClient(api_key="k", http_options=explicit_opts)
    self.assertEqual(
        mock_genai.call_args.kwargs["http_options"].api_version, "v1alpha"
    )

  def test_invalid_turn_coverage_raises_value_error(self):
    with self.assertRaisesRegex(ValueError, "Unknown turn_coverage 'bogus'"):
      gemini_live.GeminiLiveClient(api_key="test-key", turn_coverage="bogus")

  def test_missing_api_key_raises_value_error(self):
    with mock.patch.dict(os.environ, clear=True):
      with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
        gemini_live.GeminiLiveClient()

  @parameterized.named_parameters(
      (
          "google_api_key_fallback",
          {"GOOGLE_API_KEY": "fallback"},
          None,
          "fallback",
      ),
      (
          "gemini_api_key_over_google",
          {"GEMINI_API_KEY": "primary", "GOOGLE_API_KEY": "fallback"},
          None,
          "primary",
      ),
      (
          "explicit_over_env",
          {"GEMINI_API_KEY": "primary", "GOOGLE_API_KEY": "fallback"},
          "explicit",
          "explicit",
      ),
  )
  def test_api_key_precedence(
      self,
      env: dict[str, str],
      explicit_key: str | None,
      expected_key: str,
  ):
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(genai, "Client") as mock_genai,
    ):
      gemini_live.GeminiLiveClient(api_key=explicit_key)
    mock_genai.assert_called_once_with(
        api_key=expected_key,
        vertexai=False,
        http_options={"api_version": "v1beta"},
    )


class GeminiSessionTest(parameterized.TestCase):

  def test_connect_sends_media_and_reads_multiple_turns_until_close(self):
    raw_session = _make_raw_session([
        [
            types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    model_turn=types.Content(
                        parts=[
                            types.Part(inline_data=types.Blob(data=b"\x01\x02"))
                        ]
                    ),
                    turn_complete=True,
                )
            )
        ],
        [
            types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    output_transcription=types.Transcription(text="Done."),
                    turn_complete=True,
                )
            )
        ],
    ])
    connected_calls: list[tuple[str, str | None]] = []

    @contextlib.asynccontextmanager
    async def fake_connect(*, model: str, config: types.LiveConnectConfig):
      handle = (
          config.session_resumption.handle
          if config.session_resumption
          else None
      )
      connected_calls.append((model, handle))
      yield raw_session

    client = gemini_live.GeminiLiveClient("gemini-3.8-live", api_key="test-key")
    with mock.patch.object(
        client._client.aio.live, "connect", new=fake_connect
    ):

      async def exercise():
        async with client.connect(resume_handle="resume-1") as session:
          await session.send_audio(b"\x00\x00", 16000)
          await session.send_frame(b"\xff\xd8\xff\xd9")
          await session.end_audio()
          return [event async for event in session.receive()]

      events = asyncio.run(exercise())

    self.assertEqual(connected_calls, [("gemini-3.8-live", "resume-1")])
    self.assertEqual(
        [
            call.kwargs
            for call in raw_session.send_realtime_input.call_args_list
        ],
        [
            {
                "audio": types.Blob(
                    data=b"\x00\x00", mime_type="audio/pcm;rate=16000"
                )
            },
            {
                "video": types.Blob(
                    data=b"\xff\xd8\xff\xd9", mime_type="image/jpeg"
                )
            },
            {"audio_stream_end": True},
        ],
    )
    self.assertEqual(
        events,
        [
            base.ServerEvent(base.AUDIO, audio=b"\x01\x02"),
            base.ServerEvent(base.TURN_COMPLETE),
            base.ServerEvent(base.OUTPUT_TRANSCRIPT, text="Done."),
            base.ServerEvent(base.TURN_COMPLETE),
        ],
    )

  def test_receive_stops_when_raw_receive_ends_without_messages(self):
    raw_session = mock.create_autospec(genai_live.AsyncSession, instance=True)
    calls = 0

    async def receive():
      nonlocal calls
      calls += 1
      if calls == 1:
        yield types.LiveServerMessage(
            server_content=types.LiveServerContent(
                output_transcription=types.Transcription(text="Hi"),
                turn_complete=True,
            )
        )

    raw_session.receive.side_effect = receive

    async def exercise():
      async with _open_session_with_raw(raw_session) as session:
        return [event async for event in session.receive()]

    events = asyncio.run(asyncio.wait_for(exercise(), timeout=0.5))

    self.assertEqual(calls, 2)
    self.assertEqual(
        events,
        [
            base.ServerEvent(base.OUTPUT_TRANSCRIPT, text="Hi"),
            base.ServerEvent(base.TURN_COMPLETE),
        ],
    )

  @parameterized.named_parameters(
      ("api_429", genai_errors.APIError(429, "rate limit")),
      ("api_1001", genai_errors.APIError(1001, "going away")),
      ("api_1005", genai_errors.APIError(1005, "no status")),
      ("api_1006", genai_errors.APIError(1006, "abnormal")),
      ("api_1011", genai_errors.APIError(1011, "internal")),
      ("api_1012", genai_errors.APIError(1012, "service restart")),
      ("api_1013", genai_errors.APIError(1013, "try again later")),
      ("api_1014", genai_errors.APIError(1014, "bad gateway")),
      ("server_503", genai_errors.ServerError(503, "unavailable")),
      (
          "ws_1000",
          ws_exceptions.ConnectionClosed(ws_frames.Close(1000, "ok"), None),
      ),
      (
          "ws_1001",
          ws_exceptions.ConnectionClosed(ws_frames.Close(1001, "away"), None),
      ),
      (
          "ws_1005",
          ws_exceptions.ConnectionClosed(ws_frames.Close(1005, ""), None),
      ),
      (
          "ws_1006",
          ws_exceptions.ConnectionClosed(
              ws_frames.Close(1006, "abnormal"), None
          ),
      ),
      ("ws_no_frame", ws_exceptions.ConnectionClosed(None, None)),
      ("http_429", ws_exceptions.InvalidStatus(_http_response(429))),
      ("http_500", ws_exceptions.InvalidStatus(_http_response(500))),
      ("http_502", ws_exceptions.InvalidStatus(_http_response(502))),
  )
  def test_receive_translates_transient_errors_to_connection_error(self, err):
    raw_session = _make_raw_session([err])

    async def exercise():
      async with _open_session_with_raw(raw_session) as session:
        await session.receive().__anext__()

    with self.assertRaises(ConnectionError):
      asyncio.run(exercise())

  def test_send_methods_translate_transient_errors_to_connection_error(self):
    raw_session = _make_raw_session()
    raw_session.send_realtime_input.side_effect = (
        ws_exceptions.ConnectionClosed(None, None)
    )

    async def exercise():
      async with _open_session_with_raw(raw_session) as session:
        with self.assertRaises(ConnectionError):
          await session.send_audio(b"\x00\x00", 16000)
        with self.assertRaises(ConnectionError):
          await session.send_frame(b"\xff\xd8\xff\xd9")
        with self.assertRaises(ConnectionError):
          await session.end_audio()

    asyncio.run(exercise())

  @parameterized.named_parameters(
      ("api_1000_on_connect", genai_errors.APIError(1000, "closed")),
      ("api_1011_on_connect", genai_errors.APIError(1011, "internal")),
      ("http_502_on_connect", ws_exceptions.InvalidStatus(_http_response(502))),
  )
  def test_connect_translates_transient_errors_to_connection_error(self, err):

    @contextlib.asynccontextmanager
    async def fail_connect(*, model: str, config: types.LiveConnectConfig):
      del model, config
      raise err
      yield  # pragma: no cover

    client = gemini_live.GeminiLiveClient(api_key="test-key")
    with mock.patch.object(
        client._client.aio.live, "connect", new=fail_connect
    ):

      async def open_session():
        async with client.connect():
          pass

      with self.assertRaises(ConnectionError):
        asyncio.run(open_session())

  @parameterized.named_parameters(
      (
          "client_400",
          genai_errors.ClientError(400, {"error": {"message": "bad config"}}),
      ),
      ("api_1007", genai_errors.APIError(1007, "Invalid payload")),
      (
          "ws_1008",
          ws_exceptions.ConnectionClosed(
              ws_frames.Close(1008, "policy violation"), None
          ),
      ),
      ("http_403", ws_exceptions.InvalidStatus(_http_response(403))),
      ("http_428", ws_exceptions.InvalidStatus(_http_response(428))),
      ("http_430", ws_exceptions.InvalidStatus(_http_response(430))),
      ("http_499", ws_exceptions.InvalidStatus(_http_response(499))),
  )
  def test_fatal_errors_propagate_untranslated(self, err):
    send_raw = _make_raw_session()
    send_raw.send_realtime_input.side_effect = err
    recv_raw = _make_raw_session([err])

    async def exercise():
      async with _open_session_with_raw(send_raw) as session:
        with self.assertRaises(type(err)):
          await session.send_audio(b"\x00\x00", 16000)
      async with _open_session_with_raw(recv_raw) as session:
        with self.assertRaises(type(err)):
          await session.receive().__anext__()

    asyncio.run(exercise())

  def test_run_tape_resumes_with_handle_on_go_away(self):
    root = self.create_tempdir().full_path
    tape = schemas.Tape(
        tape_id="a", tape_dir="/unused", duration_s=0.2, expectations=()
    )
    first_session = _make_raw_session([
        [
            types.LiveServerMessage(
                session_resumption_update=types.LiveServerSessionResumptionUpdate(
                    new_handle="h-resumed", resumable=True
                ),
                go_away=types.LiveServerGoAway(time_left="10s"),
            )
        ],
    ])
    second_session = _make_raw_session(
        [[
            types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    model_turn=types.Content(
                        parts=[
                            types.Part(inline_data=types.Blob(data=b"\x05\x00"))
                        ]
                    ),
                    turn_complete=True,
                )
            )
        ]],
        stay_open=True,
    )
    handles_seen: list[str | None] = []
    sessions = [first_session, second_session]

    @contextlib.asynccontextmanager
    async def fake_connect(*, model: str, config: types.LiveConnectConfig):
      del model
      handles_seen.append(
          config.session_resumption.handle
          if config.session_resumption
          else None
      )
      yield sessions.pop(0)

    client = gemini_live.GeminiLiveClient(api_key="test-key")
    media = media_lib.Media(
        audio_chunks=[b"\x00\x00" * 160, b"\x00\x00" * 160],
        sample_rate=16000,
        chunk_samples=160,
        frames=[media_lib.Frame(0.0, b"\xff\xd8\xff\xd9")],
    )
    rollout_dir = os.path.join(root, "rollouts", "a")
    with mock.patch.object(
        client._client.aio.live, "connect", new=fake_connect
    ):
      result = asyncio.run(
          inference.run_tape(
              tape, client, rollout_dir, media=media, speed=_TEST_SPEED
          )
      )

    self.assertEqual(result, inference.TapeResult("a", "completed", sessions=2))
    self.assertEqual(handles_seen, [None, "h-resumed"])

  def test_run_tape_restarts_from_scratch_on_websocket_drop(self):
    root = self.create_tempdir().full_path
    tape = schemas.Tape(
        tape_id="a", tape_dir="/unused", duration_s=0.2, expectations=()
    )
    first_session = _make_raw_session([
        [
            types.LiveServerMessage(
                session_resumption_update=types.LiveServerSessionResumptionUpdate(
                    new_handle="h-stale", resumable=True
                )
            )
        ],
        genai_errors.APIError(1011, "Internal error"),
    ])
    second_session = _make_raw_session(
        [[
            types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    model_turn=types.Content(
                        parts=[
                            types.Part(inline_data=types.Blob(data=b"\x05\x00"))
                        ]
                    ),
                    turn_complete=True,
                )
            )
        ]],
        stay_open=True,
    )
    handles_seen: list[str | None] = []
    sessions = [first_session, second_session]

    @contextlib.asynccontextmanager
    async def fake_connect(*, model: str, config: types.LiveConnectConfig):
      del model
      handles_seen.append(
          config.session_resumption.handle
          if config.session_resumption
          else None
      )
      yield sessions.pop(0)

    client = gemini_live.GeminiLiveClient(api_key="test-key")
    media = media_lib.Media(
        audio_chunks=[b"\x00\x00" * 160, b"\x00\x00" * 160],
        sample_rate=16000,
        chunk_samples=160,
        frames=[media_lib.Frame(0.0, b"\xff\xd8\xff\xd9")],
    )
    rollout_dir = os.path.join(root, "rollouts", "a")
    with mock.patch.object(
        client._client.aio.live, "connect", new=fake_connect
    ):
      result = asyncio.run(
          inference.run_tape(
              tape, client, rollout_dir, media=media, speed=_TEST_SPEED
          )
      )

    self.assertEqual(result, inference.TapeResult("a", "completed", sessions=1))
    self.assertEqual(handles_seen, [None, None])

  def test_run_tape_logs_usage_metadata_to_events_jsonl(self):
    root = self.create_tempdir().full_path
    tape = schemas.Tape(
        tape_id="u1", tape_dir="/unused", duration_s=0.2, expectations=()
    )
    raw_session = _make_raw_session(
        [[
            types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    model_turn=types.Content(
                        parts=[
                            types.Part(inline_data=types.Blob(data=b"\x05\x00"))
                        ]
                    ),
                    turn_complete=True,
                ),
                usage_metadata=types.UsageMetadata(
                    prompt_token_count=200,
                    response_token_count=40,
                    thoughts_token_count=10,
                    total_token_count=240,
                ),
            )
        ]],
        stay_open=True,
    )

    @contextlib.asynccontextmanager
    async def fake_connect(*, model: str, config: types.LiveConnectConfig):
      del model, config
      yield raw_session

    client = gemini_live.GeminiLiveClient("gemini-3.8-live", api_key="test-key")
    media = media_lib.Media(
        audio_chunks=[b"\x00\x00" * 160],
        sample_rate=16000,
        chunk_samples=160,
        frames=[],
    )
    rollout_dir = os.path.join(root, "rollouts", "u1")
    with mock.patch.object(
        client._client.aio.live, "connect", new=fake_connect
    ):
      result = asyncio.run(
          inference.run_tape(
              tape, client, rollout_dir, media=media, speed=_TEST_SPEED
          )
      )

    self.assertEqual(
        result, inference.TapeResult("u1", "completed", sessions=1)
    )
    with open(
        os.path.join(rollout_dir, schemas.EVENTS_FILENAME), encoding="utf-8"
    ) as f:
      events = [json.loads(line) for line in f]
    usage_events = [e for e in events if e.get("type") == "usage"]
    self.assertLen(usage_events, 1)
    self.assertEqual(usage_events[0]["provider"], "gemini")
    self.assertEqual(usage_events[0]["model"], "gemini-3.8-live")
    self.assertEqual(usage_events[0]["input_tokens"], 200)
    self.assertEqual(usage_events[0]["output_tokens"], 50)
    self.assertEqual(usage_events[0]["output_reasoning_tokens"], 10)
    self.assertEqual(usage_events[0]["total_tokens"], 250)


if __name__ == "__main__":
  absltest.main()
