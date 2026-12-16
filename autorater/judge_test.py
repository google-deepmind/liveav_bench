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

"""Tests for `liveav_bench.autorater.judge` (`MockJudge` and `GeminiJudge`)."""

from __future__ import annotations

import asyncio
import builtins
from collections.abc import Sequence
import os
import random
import sys
import time
import types as py_types
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import schemas
from liveav_bench.autorater import judge
from liveav_bench.autorater import parser
from liveav_bench.autorater import prompts

# pylint: disable=g-import-not-at-top
try:
  from google import genai
  from google.genai import errors as genai_errors
  from google.genai import types as genai_types

  _HAS_GENAI = True
except ImportError:
  genai = cast(Any, None)
  genai_errors = cast(Any, None)
  genai_types = cast(Any, None)
  _HAS_GENAI = False
# pylint: enable=g-import-not-at-top


class _FakeAsyncModels:
  """Scripted replacement for `genai.Client.aio.models`."""

  def __init__(self, outcomes: Sequence[Any]):
    self._outcomes = list(outcomes)
    self.calls: list[dict[str, Any]] = []

  async def generate_content(
      self, *, model: str, contents: str, config: Any
  ) -> Any:
    self.calls.append({"model": model, "contents": contents, "config": config})
    if not self._outcomes:
      raise AssertionError("Unexpected extra generate_content call.")
    outcome = self._outcomes.pop(0)
    if callable(outcome):
      return await outcome()
    if isinstance(outcome, BaseException):
      raise outcome
    return outcome


class _FakeSyncModels:
  """Scripted replacement for `genai.Client.models`."""

  def __init__(self, get_outcomes: Sequence[Any] = ()):
    self._get_outcomes = list(get_outcomes)
    self.get_calls: list[str] = []

  def get(self, *, model: str) -> Any:
    self.get_calls.append(model)
    if self._get_outcomes:
      outcome = self._get_outcomes.pop(0)
      if isinstance(outcome, BaseException):
        raise outcome
      return outcome
    return py_types.SimpleNamespace(name=model)


class _FakeClient:
  """Minimal fake `genai.Client` with sync `models` and async `aio.models`."""

  def __init__(
      self,
      outcomes: Sequence[Any] = (),
      *,
      get_outcomes: Sequence[Any] = (),
  ):
    self.models = _FakeSyncModels(get_outcomes=get_outcomes)
    self.async_models = _FakeAsyncModels(outcomes)
    self.closed = False

    async def _aclose() -> None:
      self.closed = True

    self.aio = py_types.SimpleNamespace(
        models=self.async_models, aclose=_aclose
    )


def _client_error(code: int, status: str, message: str = "err") -> Exception:
  return genai_errors.ClientError(
      code, {"error": {"code": code, "status": status, "message": message}}
  )


def _server_error(code: int, status: str, message: str = "srv") -> Exception:
  return genai_errors.ServerError(
      code, {"error": {"code": code, "status": status, "message": message}}
  )


class MockJudgeTest(parameterized.TestCase):

  def test_preflight_succeeds_without_network(self) -> None:
    mock_judge = judge.MockJudge()
    self.assertIsNone(mock_judge.preflight())

  def test_describe_has_non_colliding_metadata_keys(self) -> None:
    mock_judge = judge.MockJudge(model="mock-v1")
    desc = mock_judge.describe()
    self.assertEqual(desc, {"judge": "mock", "model": "mock-v1"})
    for forbidden in ("api_key", "tape_id", "status", "records"):
      self.assertNotIn(forbidden, desc)

  def test_rate_content_returns_isolated_copy_and_records_prompt(self) -> None:
    mock_judge = judge.MockJudge()
    verdict = asyncio.run(mock_judge.rate_content("prompt one"))
    self.assertEqual(verdict["score"], 5)
    self.assertNotIn("claims_lure", verdict)
    verdict["score"] = 1
    second = asyncio.run(mock_judge.rate_content("prompt two"))
    self.assertEqual(second["score"], 5)
    self.assertEqual(mock_judge.content_prompts, ["prompt one", "prompt two"])

  def test_rate_unit_populates_all_requested_flags(self) -> None:
    mock_judge = judge.MockJudge(unit_verdict={"miscounted": True})
    verdict = asyncio.run(
        mock_judge.rate_unit("unit prompt", parser.NARRATION_FLAGS)
    )
    for flag in parser.NARRATION_FLAGS:
      self.assertEqual(verdict[flag], flag == "miscounted")
    self.assertEqual(
        mock_judge.unit_calls, [("unit prompt", parser.NARRATION_FLAGS)]
    )

  def test_rate_guidance_returns_isolated_copy_and_records_prompt(
      self,
  ) -> None:
    mock_judge = judge.MockJudge(
        guidance_verdict={
            "span": "00:05.00-00:06.00",
            "verdict": "correct_next",
            "earlier_span": None,
            "reasoning": "gave step right on time",
        }
    )
    verdict = asyncio.run(mock_judge.rate_guidance("guidance prompt"))
    self.assertEqual(verdict["verdict"], "correct_next")
    self.assertEqual(verdict["span"], "00:05.00-00:06.00")
    verdict["verdict"] = "wrong"
    second = asyncio.run(mock_judge.rate_guidance("guidance prompt 2"))
    self.assertEqual(second["verdict"], "correct_next")
    self.assertEqual(
        mock_judge.guidance_prompts, ["guidance prompt", "guidance prompt 2"]
    )

  def test_rate_unit_rejects_empty_flags(self) -> None:
    mock_judge = judge.MockJudge()
    with self.assertRaises(ValueError):
      asyncio.run(mock_judge.rate_unit("unit prompt", ()))

  def test_rate_behavior_returns_configured_tag_and_records_payload(
      self,
  ) -> None:
    mock_judge = judge.MockJudge(behavior_tag="C_RESUME")
    payload = {"input_clean": "uh huh", "output_noisy": "keep going"}
    tag = asyncio.run(mock_judge.rate_behavior(payload))
    self.assertEqual(tag, "C_RESUME")
    self.assertEqual(mock_judge.behavior_payloads, [payload])

  @parameterized.named_parameters(
      ("empty_model", {"model": "  "}),
      ("invalid_behavior_tag", {"behavior_tag": "NOT_A_TAG"}),
      ("invalid_content_score", {"content_verdict": {"score": 9}}),
      ("invalid_unit_flag_type", {"unit_verdict": {"miscounted": "yes"}}),
      (
          "invalid_guidance_verdict_tag",
          {
              "guidance_verdict": {
                  "span": "00:01.00-00:02.00",
                  "verdict": "bogus",
              }
          },
      ),
  )
  def test_invalid_init_args_raise_judge_config_error(
      self, kwargs: dict[str, Any]
  ) -> None:
    with self.assertRaises(judge.JudgeConfigError):
      judge.MockJudge(**kwargs)


@absltest.skipUnless(_HAS_GENAI, "google-genai not installed")
class GeminiJudgeConfigTest(parameterized.TestCase):

  def test_missing_google_genai_raises_helpful_value_error(self) -> None:
    real_import = builtins.__import__

    def _blocking_import(
        name: str,
        globals_dict: Any = None,
        locals_dict: Any = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> Any:
      if name == "google" or name.startswith("google.genai"):
        raise ImportError("No module named 'google.genai'")
      return real_import(name, globals_dict, locals_dict, fromlist, level)

    with (
        mock.patch.dict(sys.modules, {"google.genai": None}),
        mock.patch.object(builtins, "__import__", side_effect=_blocking_import),
    ):
      with self.assertRaises(ValueError) as ctx:
        judge.GeminiJudge(api_key="test-key")
    self.assertIsInstance(ctx.exception, judge.JudgeConfigError)
    self.assertIn('install "liveav_bench[gemini]"', str(ctx.exception))

  def test_missing_api_key_raises_judge_config_error(self) -> None:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    }
    with mock.patch.dict(os.environ, env, clear=True):
      with self.assertRaises(judge.JudgeConfigError):
        judge.GeminiJudge()

  def test_uses_gemini_api_key_env_and_optional_base_url(self) -> None:
    fake_client = _FakeClient()
    env = {
        k: v for k, v in os.environ.items() if k != "GOOGLE_GENAI_API_VERSION"
    }
    env.update(
        {"GEMINI_API_KEY": "env-secret-key", "GOOGLE_API_KEY": "fallback"}
    )
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(
            genai, "Client", autospec=True, return_value=fake_client
        ) as client_ctor,
    ):
      gem = judge.GeminiJudge(
          model="gemini-4-hydrogen",
          base_url="https://example.invalid/v1beta",
      )
    client_ctor.assert_called_once()
    kwargs = client_ctor.call_args.kwargs
    self.assertEqual(kwargs["api_key"], "env-secret-key")
    self.assertFalse(kwargs["vertexai"])
    self.assertEqual(
        kwargs["http_options"],
        genai_types.HttpOptions(
            base_url="https://example.invalid/v1beta",
            api_version="v1beta",
        ),
    )
    desc = gem.describe()
    self.assertEqual(
        desc,
        {
            "judge": "gemini",
            "model": "gemini-4-hydrogen",
            "base_url": "https://example.invalid/v1beta",
        },
    )
    self.assertNotIn("env-secret-key", str(desc))
    self.assertNotIn("env-secret-key", repr(gem))

  @parameterized.named_parameters(
      (
          "defaults_v1beta_without_base_url",
          None,
          None,
          lambda: genai_types.HttpOptions(api_version="v1beta"),
      ),
      (
          "defaults_v1beta_on_blank_env",
          None,
          "   ",
          lambda: genai_types.HttpOptions(api_version="v1beta"),
      ),
      (
          "respects_env_api_version_without_base_url",
          None,
          "v1alpha",
          lambda: None,
      ),
      (
          "respects_env_api_version_with_base_url",
          "https://example.invalid",
          "v1alpha",
          lambda: genai_types.HttpOptions(base_url="https://example.invalid"),
      ),
  )
  def test_http_options_defaults_v1beta_and_respects_env_api_version(
      self,
      base_url: str | None,
      env_api_version: str | None,
      expected_factory: Any,
  ) -> None:
    env = {
        k: v for k, v in os.environ.items() if k != "GOOGLE_GENAI_API_VERSION"
    }
    if env_api_version is not None:
      env["GOOGLE_GENAI_API_VERSION"] = env_api_version
    fake_client = _FakeClient()
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(
            genai, "Client", autospec=True, return_value=fake_client
        ) as client_ctor,
    ):
      judge.GeminiJudge(api_key="test-key", base_url=base_url)
    client_ctor.assert_called_once_with(
        api_key="test-key",
        vertexai=False,
        http_options=expected_factory(),
    )

  @parameterized.named_parameters(
      ("empty_model", {"model": ""}),
      ("zero_max_attempts", {"max_attempts": 0}),
      ("non_positive_timeout", {"timeout_s": 0.0}),
      ("zero_max_output_tokens", {"max_output_tokens": 0}),
      ("negative_thinking_budget", {"thinking_budget": -1}),
      ("bool_thinking_budget", {"thinking_budget": True}),
      ("blank_base_url", {"base_url": "   "}),
  )
  def test_invalid_hyperparams_raise_judge_config_error(
      self, kwargs: dict[str, Any]
  ) -> None:
    fake_client = _FakeClient()
    with self.assertRaises(judge.JudgeConfigError):
      judge.GeminiJudge(client=fake_client, **kwargs)


@absltest.skipUnless(_HAS_GENAI, "google-genai not installed")
class GeminiJudgePreflightTest(parameterized.TestCase):

  def test_preflight_checks_all_prompts_and_is_idempotent(self) -> None:
    fake_client = _FakeClient()
    loaded_kinds: list[str] = []
    orig_load_prompt = prompts.load_prompt

    def _spy_load_prompt(kind: str) -> str:
      loaded_kinds.append(kind)
      return orig_load_prompt(kind)

    gem = judge.GeminiJudge(model="gemini-4-hydrogen", client=fake_client)
    with mock.patch.object(
        prompts, "load_prompt", autospec=True, side_effect=_spy_load_prompt
    ):
      gem.preflight()
      gem.preflight()

    self.assertEqual(tuple(loaded_kinds), prompts.PROMPT_KINDS)
    self.assertEqual(fake_client.models.get_calls, ["gemini-4-hydrogen"])

  def test_preflight_sleeps_and_retries_once_on_transient_error(self) -> None:
    fake_client = _FakeClient(
        get_outcomes=[
            ConnectionError("temporary blip"),
            py_types.SimpleNamespace(name="gemini-4-hydrogen"),
        ]
    )
    gem = judge.GeminiJudge(model="gemini-4-hydrogen", client=fake_client)
    with mock.patch.object(time, "sleep", autospec=True) as mock_sleep:
      gem.preflight()
    self.assertLen(fake_client.models.get_calls, 2)
    mock_sleep.assert_called_once_with(judge.RETRY_BASE_DELAY_S)

  @parameterized.named_parameters(
      ("bad_request_400", 400, "INVALID_ARGUMENT"),
      ("unauthenticated_401", 401, "UNAUTHENTICATED"),
      ("permission_denied_403", 403, "PERMISSION_DENIED"),
      ("not_found_404", 404, "NOT_FOUND"),
  )
  def test_preflight_fast_fails_without_retry_and_redacts_secret(
      self, code: int, status: str
  ) -> None:
    secret = "AIzaSySecretTokenValue"
    fake_client = _FakeClient(
        get_outcomes=[
            _client_error(
                code,
                status,
                f"denied for {secret} at https://host/v1?key={secret}",
            )
        ]
    )
    gem = judge.GeminiJudge(api_key=secret, client=fake_client)
    with mock.patch.object(time, "sleep", autospec=True) as mock_sleep:
      with self.assertRaises(judge.JudgeConfigError) as ctx:
        gem.preflight()
    self.assertLen(fake_client.models.get_calls, 1)
    mock_sleep.assert_not_called()
    self.assertNotIn(secret, str(ctx.exception))
    self.assertIn("[REDACTED]", str(ctx.exception))
    self.assertIsNone(ctx.exception.__cause__)

  @parameterized.named_parameters(
      ("rate_limit_429", lambda: _client_error(429, "RESOURCE_EXHAUSTED")),
      ("unavailable_503", lambda: _server_error(503, "UNAVAILABLE")),
      ("network_down", lambda: ConnectionError("temporary DNS error")),
  )
  def test_preflight_raises_judge_error_after_transient_retry(
      self, exc_factory: Any
  ) -> None:
    exc = exc_factory()
    fake_client = _FakeClient(get_outcomes=[exc, exc])
    gem = judge.GeminiJudge(client=fake_client)
    with mock.patch.object(time, "sleep", autospec=True) as mock_sleep:
      with self.assertRaises(judge.JudgeError) as ctx:
        gem.preflight()
    self.assertLen(fake_client.models.get_calls, 2)
    mock_sleep.assert_called_once_with(judge.RETRY_BASE_DELAY_S)
    self.assertIsNone(ctx.exception.__cause__)

  def test_short_api_key_does_not_corrupt_error_text(self) -> None:
    fake_client = _FakeClient(
        get_outcomes=[
            _client_error(
                401,
                "UNAUTHENTICATED",
                "invalid api key at https://host/v1?key=a",
            )
        ]
    )
    gem = judge.GeminiJudge(api_key="a", client=fake_client)
    with self.assertRaises(judge.JudgeConfigError) as ctx:
      gem.preflight()
    self.assertIn(
        "invalid api key at https://host/v1?key=[REDACTED]",
        str(ctx.exception),
    )


@absltest.skipUnless(_HAS_GENAI, "google-genai not installed")
class GeminiJudgeRetryAndRatingTest(parameterized.TestCase):

  def _make_judge(
      self,
      outcomes: Sequence[Any],
      *,
      api_key: str | None = None,
      max_attempts: int = judge.MAX_ATTEMPTS,
      timeout_s: float = 5.0,
  ) -> tuple[judge.GeminiJudge, _FakeClient, list[float]]:
    fake_client = _FakeClient(outcomes)
    sleeps: list[float] = []

    async def _fake_sleep(delay: float) -> None:
      sleeps.append(delay)

    gem = judge.GeminiJudge(
        model=judge.DEFAULT_JUDGE_MODEL,
        api_key=api_key,
        max_attempts=max_attempts,
        timeout_s=timeout_s,
        client=fake_client,
        sleep_fn=_fake_sleep,
        rng=random.Random(0),
    )
    return gem, fake_client, sleeps

  def test_rate_content_succeeds_and_passes_generation_config(self) -> None:
    gem, fake_client, sleeps = self._make_judge([
        py_types.SimpleNamespace(
            text='{"score": 5, "response_span": "00:02.00-00:04.00"}'
        )
    ])
    verdict = asyncio.run(gem.rate_content("Rate this reply."))
    self.assertEqual(verdict["score"], 5)
    self.assertEmpty(sleeps)
    self.assertLen(fake_client.async_models.calls, 1)
    call = fake_client.async_models.calls[0]
    self.assertEqual(call["model"], judge.DEFAULT_JUDGE_MODEL)
    self.assertEqual(call["contents"], "Rate this reply.")
    self.assertIsNone(call["config"].temperature)
    self.assertIsNone(call["config"].system_instruction)
    self.assertIsNotNone(call["config"].thinking_config)
    self.assertEqual(
        str(call["config"].thinking_config.thinking_level)
        .upper()
        .split(".")[-1],
        judge.DEFAULT_THINKING_LEVEL,
    )

  def test_thinking_budget_none_omits_thinking_config(self) -> None:
    fake_client = _FakeClient([py_types.SimpleNamespace(text='{"score": 5}')])
    gem = judge.GeminiJudge(client=fake_client, thinking_budget=None)
    verdict = asyncio.run(gem.rate_content("No thinking cap."))
    self.assertEqual(verdict["score"], 5)
    self.assertIsNone(
        fake_client.async_models.calls[0]["config"].thinking_config
    )

  def test_rate_unit_validates_and_returns_flags(self) -> None:
    gem, _, _ = self._make_judge([
        py_types.SimpleNamespace(
            text=(
                '{"premature": false, "repeated": false,'
                ' "miscounted": true, "invented": false}'
            )
        )
    ])
    verdict = asyncio.run(gem.rate_unit("unit prompt", parser.NARRATION_FLAGS))
    self.assertTrue(verdict["miscounted"])

  def test_rate_guidance_validates_and_retries_malformed_verdict(self) -> None:
    gem, fake_client, sleeps = self._make_judge([
        py_types.SimpleNamespace(
            text='{"span": "00:05.00-00:06.00", "verdict": "not_a_verdict"}'
        ),
        py_types.SimpleNamespace(
            text=(
                '{"span": "00:05.00-00:06.00", "verdict": "correct_next",'
                ' "earlier_span": null, "reasoning": "clear step"}'
            )
        ),
    ])
    verdict = asyncio.run(gem.rate_guidance("guidance prompt"))
    self.assertEqual(verdict["verdict"], "correct_next")
    self.assertEqual(verdict["span"], "00:05.00-00:06.00")
    self.assertIsNone(verdict["earlier_span"])
    self.assertLen(fake_client.async_models.calls, 2)
    self.assertLen(sleeps, 1)

  def test_rate_unit_rejects_empty_flags(self) -> None:
    gem, _, _ = self._make_judge([])
    with self.assertRaises(ValueError):
      asyncio.run(gem.rate_unit("unit prompt", ()))

  def test_rate_behavior_sends_behavior_prompt_as_system_instruction(
      self,
  ) -> None:
    gem, fake_client, _ = self._make_judge(
        [py_types.SimpleNamespace(text='{"behaviour": ["C_RESPOND"]}')]
    )
    payload = {
        "input_clean": "Hold on",
        "input_noisy": "Hold on a second",
        "output_clean": [],
        "output_noisy": "Sure",
    }
    tag = asyncio.run(gem.rate_behavior(payload))
    self.assertEqual(tag, "C_RESPOND")
    self.assertIn(tag, schemas.FDB_BEHAVIOR_TAGS)
    call = fake_client.async_models.calls[0]
    self.assertEqual(
        call["config"].system_instruction, prompts.load_prompt("behavior")
    )
    self.assertIn('"input_clean": "Hold on"', call["contents"])

  @parameterized.named_parameters(
      ("bad_request_400", 400, "INVALID_ARGUMENT"),
      ("unauthenticated_401", 401, "UNAUTHENTICATED"),
      ("permission_denied_403", 403, "PERMISSION_DENIED"),
      ("not_found_404", 404, "NOT_FOUND"),
  )
  def test_fast_fails_without_retry_on_non_retryable_client_errors(
      self, code: int, status: str
  ) -> None:
    gem, fake_client, sleeps = self._make_judge(
        [_client_error(code, status, "permanent failure")]
    )
    with self.assertRaises(judge.JudgeConfigError):
      asyncio.run(gem.rate_content("Rate this."))
    self.assertLen(fake_client.async_models.calls, 1)
    self.assertEmpty(sleeps)

  def test_retries_transient_api_network_and_parse_errors_until_success(
      self,
  ) -> None:
    gem, fake_client, sleeps = self._make_judge([
        _client_error(429, "RESOURCE_EXHAUSTED", "quota"),
        _server_error(503, "UNAVAILABLE", "overloaded"),
        ConnectionError("reset by peer"),
        py_types.SimpleNamespace(text="not valid json at all"),
        py_types.SimpleNamespace(text='{"score": 4, "reasoning": "recovered"}'),
    ])
    verdict = asyncio.run(gem.rate_content("Rate after transient errors."))
    self.assertEqual(verdict, {"score": 4, "reasoning": "recovered"})
    self.assertLen(fake_client.async_models.calls, 5)
    self.assertLen(sleeps, 4)
    for attempt, delay in enumerate(sleeps):
      base = min(
          judge.RETRY_MAX_DELAY_S, judge.RETRY_BASE_DELAY_S * (2**attempt)
      )
      self.assertGreaterEqual(delay, 0.5 * base)
      self.assertLessEqual(delay, 1.5 * base)

  def test_retries_timeout_via_wait_for_on_hung_call(self) -> None:
    async def _hang_forever() -> Any:
      await asyncio.Event().wait()

    gem, fake_client, sleeps = self._make_judge(
        [
            _hang_forever,
            py_types.SimpleNamespace(text='{"score": 5}'),
        ],
        timeout_s=0.01,
    )
    with self.assertLogs(level="WARNING") as logs:
      verdict = asyncio.run(gem.rate_content("Timeout once then succeed."))
    self.assertEqual(verdict, {"score": 5})
    self.assertLen(fake_client.async_models.calls, 2)
    self.assertLen(sleeps, 1)
    self.assertIn("TimeoutError", "\n".join(logs.output))

  def test_timeout_exhaustion_raises_judge_error_with_class_name(self) -> None:
    gem, fake_client, sleeps = self._make_judge(
        [TimeoutError(), TimeoutError()],
        max_attempts=2,
    )
    with self.assertRaises(judge.JudgeError) as ctx:
      asyncio.run(gem.rate_content("Timeout always."))
    self.assertLen(fake_client.async_models.calls, 2)
    self.assertLen(sleeps, 1)
    self.assertIn("TimeoutError", str(ctx.exception))

  def test_exhausting_retries_raises_judge_error_and_redacts_secret(
      self,
  ) -> None:
    secret = "AIzaSuperSecretKey12345"
    gem, fake_client, sleeps = self._make_judge(
        [
            _server_error(
                500,
                "INTERNAL",
                f"boom with {secret} and ?key={secret}",
            )
            for _ in range(judge.MAX_ATTEMPTS)
        ],
        api_key=secret,
    )
    with self.assertRaises(judge.JudgeError) as ctx:
      asyncio.run(gem.rate_content("Always failing prompt."))
    self.assertLen(fake_client.async_models.calls, judge.MAX_ATTEMPTS)
    self.assertLen(sleeps, judge.MAX_ATTEMPTS - 1)
    self.assertNotIn(secret, str(ctx.exception))
    self.assertIn("[REDACTED]", str(ctx.exception))
    self.assertIsNone(ctx.exception.__cause__)

  def test_aclose_closes_owned_client(self) -> None:
    owned = _FakeClient()
    with mock.patch.object(genai, "Client", autospec=True, return_value=owned):
      gem_owned = judge.GeminiJudge(api_key="owned-key")
    asyncio.run(gem_owned.aclose())
    self.assertTrue(owned.closed)

  def test_aclose_does_not_close_injected_client(self) -> None:
    injected = _FakeClient()
    gem_injected = judge.GeminiJudge(client=injected)
    asyncio.run(gem_injected.aclose())
    self.assertFalse(injected.closed)


if __name__ == "__main__":
  absltest.main()
