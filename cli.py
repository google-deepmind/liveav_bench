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

"""The `liveav_bench` command line.

Subcommands:
  download    Fetch and unpack a tape archive into a tapes folder.
  validate    Check tape, rollout, and rating folders against FORMATS.md.
  infer       Stream tapes to a live model and record rollouts.
  transcribe  Generate word-aligned transcript.json files for rollouts.
  rate        Score rollouts with code-timed metrics and an LLM judge.
  score       Recompute summary metrics offline from saved ratings.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable, Mapping, Sequence
import functools
import importlib
import json
import os
import sys
from typing import Any

from liveav_bench import clients
from liveav_bench import dataset
from liveav_bench import download
from liveav_bench import inference
from liveav_bench import rating
from liveav_bench import transcription
from liveav_bench import validation
from liveav_bench.autorater import judge as judge_lib
from liveav_bench.clients import base
from liveav_bench.clients import mock as mock_client
from liveav_bench.metrics import scoring
from liveav_bench.metrics import vad as vad_lib

_EXIT_INVALID = 2
_EXIT_ERROR = 1


def _redact_secret(text: str) -> str:
  """Scrubs URL credentials, token query params, and configured API keys."""
  return inference.redact_secrets(text)


def _resolve_gemini_api_key() -> str | None:
  """Resolves a stripped API key from `GEMINI_API_KEY` or `GOOGLE_API_KEY`."""
  for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
    val = (os.environ.get(env_var) or "").strip()
    if val:
      return val
  return None


def _parse_tape_ids(raw: str | None) -> list[str] | None:
  """Splits a comma-separated `--tapes` flag into non-empty tape ids."""
  if raw is None:
    return None
  tape_ids = [t.strip() for t in raw.split(",") if t.strip()]
  if not tape_ids:
    raise ValueError("--tapes must list at least one tape id.")
  return tape_ids


def _add_download_parser(subparsers: argparse._SubParsersAction) -> None:
  """Adds the `download` subcommand and its flags."""
  description = "Fetch and unpack a tape archive (FORMATS.md)."
  parser = subparsers.add_parser(
      "download",
      help=description,
      description=description,
      allow_abbrev=False,
  )
  parser.add_argument(
      "--source",
      default=None,
      help=(
          "http(s) URL or local path of a .zip/.tar.gz of tape folders."
          " Defaults to the official archive once it is published."
      ),
  )
  parser.add_argument(
      "--tapes_dir", default="tapes", help="Folder to unpack tapes into."
  )
  parser.add_argument(
      "--sha256", default=None, help="Expected SHA-256 of the archive."
  )


def _add_validate_parser(subparsers: argparse._SubParsersAction) -> None:
  """Adds the `validate` subcommand and its flags."""
  description = "Check tape, rollout, and rating folders against FORMATS.md."
  parser = subparsers.add_parser(
      "validate",
      help=description,
      description=description,
      allow_abbrev=False,
  )
  parser.add_argument(
      "--tapes_dir",
      default=argparse.SUPPRESS,
      help="Tapes folder (default: tapes).",
  )
  parser.add_argument(
      "--rollouts_dir", default=None, help="Optional rollouts folder."
  )
  parser.add_argument(
      "--ratings_dir", default=None, help="Optional ratings folder."
  )
  parser.add_argument(
      "--tapes",
      default=None,
      help="Comma-separated tape ids to check (default: all).",
  )
  parser.add_argument(
      "--skip_media",
      action="store_true",
      help="Only check expectations.json, not input.mp4 / input.wav.",
  )


def _add_infer_parser(subparsers: argparse._SubParsersAction) -> None:
  """Adds the `infer` subcommand and its flags."""
  description = "Stream tapes to a live model and record rollouts."
  parser = subparsers.add_parser(
      "infer",
      help=description,
      description=description,
      allow_abbrev=False,
  )
  parser.add_argument("--tapes_dir", default="tapes", help="Tapes folder.")
  parser.add_argument(
      "--rollouts_dir", required=True, help="Folder to write rollouts into."
  )
  parser.add_argument(
      "--client",
      default="gemini_live",
      choices=list(clients.CLIENT_NAMES),
      help="Live API client. `mock` stays silent; use it for dry runs.",
  )
  parser.add_argument(
      "--model", default=None, help="Model id (default: the client's)."
  )
  parser.add_argument(
      "--base_url",
      default=None,
      help=(
          "Optional custom API endpoint URL (e.g."
          " ws://127.0.0.1:9600/v1/realtime)."
      ),
  )
  parser.add_argument(
      "--tapes",
      default=None,
      help="Comma-separated tape ids to stream (default: all).",
  )
  parser.add_argument(
      "--num_workers", type=int, default=1, help="Tapes streamed at once."
  )
  parser.add_argument(
      "--skip_existing",
      action="store_true",
      help="Keep completed rollouts built with matching client/video settings.",
  )
  parser.add_argument(
      "--no_video",
      action="store_true",
      help="Send audio only (a blind baseline).",
  )
  parser.add_argument(
      "--system_instruction", default=None, help="Optional system instruction."
  )
  parser.add_argument(
      "--thinking_level",
      default=None,
      help=(
          "Thinking level (minimal, low, medium, high) for models that support"
          " it."
      ),
  )
  parser.add_argument(
      "--proactive_video",
      action="store_true",
      help=(
          "Enable proactive audio and video in the `gemini_live` session"
          " config."
      ),
  )
  parser.add_argument(
      "--turn_coverage",
      default=None,
      help=(
          "Optional realtime input turn coverage for `gemini_live`"
          " (turn_includes_only_activity, turn_includes_all_input,"
          " turn_includes_audio_activity_and_all_video)."
      ),
  )
  parser.add_argument(
      "--max_image_history",
      type=int,
      default=None,
      help=(
          "Optional cap on `input_image` conversation items retained by"
          " `openai_realtime` (default: unset, relies on server truncation)."
      ),
  )
  parser.add_argument(
      "--image_detail",
      default=None,
      help=(
          "Optional `input_image.detail` level for `openai_realtime` (auto,"
          " low, high)."
      ),
  )
  parser.add_argument(
      "--truncation_retention_ratio",
      type=float,
      default=None,
      help=(
          "Optional retention ratio in (0, 1] for `openai_realtime`"
          " server-side truncation."
      ),
  )
  parser.add_argument(
      "--input_transcription_model",
      default=None,
      help=(
          "User audio transcription model for `openai_realtime` (default:"
          ' gpt-4o-mini-transcribe; pass "" to disable).'
      ),
  )
  parser.add_argument(
      "--representation_compact",
      default=None,
      help=(
          "Video representation compaction mode for `qwen_omni` (none, normal)."
      ),
  )


def _add_transcribe_parser(subparsers: argparse._SubParsersAction) -> None:
  """Adds the `transcribe` subcommand and its flags."""
  description = "Generate word-aligned transcript.json files for rollouts."
  parser = subparsers.add_parser(
      "transcribe",
      help=description,
      description=description,
      allow_abbrev=False,
  )
  parser.add_argument(
      "--rollouts_dir", default="rollouts", help="Rollouts folder."
  )
  parser.add_argument(
      "--tapes",
      default=None,
      help="Comma-separated tape ids to transcribe (default: all).",
  )
  parser.add_argument(
      "--backend",
      choices=("gemini", "events"),
      default="gemini",
      help="Transcription backend (`gemini` ASR or offline `events`).",
  )
  parser.add_argument(
      "--model",
      default=None,
      help=(
          "Gemini model id for transcription"
          f" (default: {transcription.DEFAULT_TRANSCRIBE_MODEL})."
      ),
  )
  parser.add_argument(
      "--base_url",
      default=None,
      help="Optional custom Gemini API endpoint URL.",
  )
  parser.add_argument(
      "--num_workers", type=int, default=1, help="Rollouts transcribed at once."
  )
  parser.add_argument(
      "--skip_existing",
      action="store_true",
      help="Keep valid existing transcript.json files.",
  )


def _add_rate_parser(subparsers: argparse._SubParsersAction) -> None:
  """Adds the `rate` subcommand and its flags."""
  description = "Score rollouts with code-timed metrics and an LLM judge."
  parser = subparsers.add_parser(
      "rate",
      help=description,
      description=description,
      allow_abbrev=False,
  )
  parser.add_argument("--tapes_dir", default="tapes", help="Tapes folder.")
  parser.add_argument(
      "--rollouts_dir", default="rollouts", help="Rollouts folder."
  )
  parser.add_argument(
      "--output_dir",
      required=True,
      help="Folder to write summary.json and ratings/<tape_id>.json into.",
  )
  parser.add_argument(
      "--judge",
      choices=("gemini", "mock"),
      default="gemini",
      help="Autorater backend (`gemini` or deterministic `mock` dry run).",
  )
  parser.add_argument(
      "--judge_model",
      default=None,
      help=f"Gemini judge model id (default: {judge_lib.DEFAULT_JUDGE_MODEL}).",
  )
  parser.add_argument(
      "--base_url",
      default=None,
      help="Optional custom Gemini API endpoint URL.",
  )
  parser.add_argument(
      "--model_vad",
      choices=("silero", "energy"),
      default=None,
      help=(
          "Model-audio VAD backend (`silero` or `energy`; default:"
          f" `{vad_lib.DEFAULT_MODEL_VAD_BACKEND}`, or `energy` with"
          " `--judge=mock`)."
      ),
  )
  parser.add_argument(
      "--model_vad_floor_dbfs",
      type=float,
      default=vad_lib.DEFAULT_MODEL_VAD_FLOOR_DBFS,
      help=(
          "RMS energy floor in dBFS for model-audio VAD (default:"
          f" {vad_lib.DEFAULT_MODEL_VAD_FLOOR_DBFS})."
      ),
  )
  parser.add_argument(
      "--model_vad_threshold",
      type=float,
      default=None,
      help=(
          "Silero speech probability threshold in (0, 1] (default:"
          f" {vad_lib.DEFAULT_SILERO_THRESHOLD}; only for"
          " `--model_vad=silero`)."
      ),
  )
  parser.add_argument(
      "--tapes",
      default=None,
      help="Comma-separated tape ids to rate (default: all).",
  )
  parser.add_argument(
      "--num_workers", type=int, default=1, help="Tapes rated at once."
  )
  parser.add_argument(
      "--max_judge_concurrency",
      type=int,
      default=16,
      help="Maximum in-flight judge requests across all tapes.",
  )
  parser.add_argument(
      "--skip_existing",
      action="store_true",
      help=(
          "Reuse completed ratings built with matching judge and model-VAD"
          " settings."
      ),
  )
  parser.add_argument(
      "--skip_media",
      action="store_true",
      help="Only check expectations.json when loading tapes, not media.",
  )


def _add_score_parser(subparsers: argparse._SubParsersAction) -> None:
  """Adds the `score` subcommand and its flags."""
  description = "Recompute summary metrics offline from saved ratings."
  parser = subparsers.add_parser(
      "score",
      help=description,
      description=description,
      allow_abbrev=False,
  )
  parser.add_argument(
      "--ratings_dir",
      required=True,
      help="Ratings folder produced by `liveav_bench rate`.",
  )
  parser.add_argument(
      "--tapes",
      default=None,
      help="Comma-separated tape ids to score (default: all).",
  )
  parser.add_argument(
      "--json",
      dest="as_json",
      action="store_true",
      help="Print the full summary dictionary as JSON instead of the table.",
  )
  parser.add_argument(
      "--baseline_ratings_dir",
      default=None,
      help=(
          "Optional ratings folder of a baseline on the same tapes; prints"
          " scorecard differences with paired 95%% intervals instead."
      ),
  )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  """Parses `liveav_bench` command-line arguments (without the program name)."""
  parser = argparse.ArgumentParser(
      prog="liveav_bench",
      description="LiveAV-Bench: audio-visual full-duplex benchmark.",
      allow_abbrev=False,
  )
  subparsers = parser.add_subparsers(dest="command", required=True)
  _add_download_parser(subparsers)
  _add_validate_parser(subparsers)
  _add_infer_parser(subparsers)
  _add_transcribe_parser(subparsers)
  _add_rate_parser(subparsers)
  _add_score_parser(subparsers)
  args = parser.parse_args(argv)
  if args.command == "validate":
    args.tapes_dir_explicit = hasattr(args, "tapes_dir")
    if not args.tapes_dir_explicit:
      args.tapes_dir = "tapes"
  return args


def _download(args: argparse.Namespace) -> int:
  """Runs `liveav_bench download` and returns its exit code."""
  try:
    result = download.download_tapes(
        args.source, args.tapes_dir, sha256=args.sha256
    )
  except (download.Error, OSError) as e:
    print(f"Download failed: {e}", file=sys.stderr)
    return _EXIT_ERROR
  print(f"Wrote {len(result.tape_ids)} tapes to {result.tapes_dir}.")
  if result.problems:
    print(validation.format_report(result.problems), file=sys.stderr)
    return _EXIT_INVALID
  return 0


def _validate(args: argparse.Namespace) -> int:
  """Runs `liveav_bench validate` and returns its exit code."""
  try:
    tape_ids = _parse_tape_ids(args.tapes)
    check_tapes = getattr(args, "tapes_dir_explicit", True) or (
        args.rollouts_dir is None and args.ratings_dir is None
    )
    problems: dict[str, list[str]] = {}
    has_tapes = True
    has_rollouts = True
    if check_tapes:
      problems.update(
          validation.validate_tapes_dir(
              args.tapes_dir, tape_ids, check_media=not args.skip_media
          )
      )
      has_tapes = bool(validation.list_subdirs(args.tapes_dir))
    if args.rollouts_dir is not None:
      rollout_problems = validation.validate_rollouts_dir(
          args.rollouts_dir, tape_ids
      )
      present_rollouts = validation.list_subdirs(args.rollouts_dir)
      has_rollouts = bool(present_rollouts)
      if not check_tapes and tape_ids is not None:
        present_set = set(present_rollouts)
        for tid in sorted(set(tape_ids)):
          if tid not in present_set:
            rollout_problems[tid] = ["no rollout folder"]
      problems.update({f"rollout {k}": v for k, v in rollout_problems.items()})
    if args.ratings_dir is not None:
      rating_problems = validation.validate_ratings_dir(
          args.ratings_dir, tape_ids=tape_ids
      )
      problems.update({f"rating {k}": v for k, v in rating_problems.items()})
  except (OSError, ValueError) as e:
    print(f"Validation failed: {e}", file=sys.stderr)
    return _EXIT_ERROR
  if problems:
    print(validation.format_report(problems), file=sys.stderr)
    return _EXIT_INVALID
  if check_tapes and not has_tapes:
    print(
        f"Validation failed: No tape folders found in {args.tapes_dir}.",
        file=sys.stderr,
    )
    return _EXIT_INVALID
  if not has_rollouts:
    print(
        f"Validation failed: No rollout folders found in {args.rollouts_dir}.",
        file=sys.stderr,
    )
    return _EXIT_INVALID
  print("All checked folders follow FORMATS.md.")
  return 0


class _ProgressPrinter:
  """Prints one progress line per completed, skipped, or failed tape."""

  def __init__(self, total: int):
    self._total = total
    self._done = 0

  def report(
      self, result: inference.TapeResult | transcription.TranscribeResult
  ) -> None:
    """Prints a progress line for `result`."""
    self._done += 1
    detail = f" ({_redact_secret(result.error)})" if result.error else ""
    print(
        f"[{self._done}/{self._total}] {result.tape_id}:"
        f" {result.status}{detail}"
    )

  def report_mapping(self, result: Mapping[str, Any]) -> None:
    """Prints a progress line for a per-tape rating dictionary."""
    self._done += 1
    error = _redact_secret(str(result.get("error", "")))
    detail = f" ({error})" if error else ""
    print(
        f"[{self._done}/{self._total}] {result.get('tape_id', '')}:"
        f" {result.get('status', '')}{detail}"
    )


def _import_client_module(name: str, requirement: str, extra: str) -> Any:
  """Lazily imports `clients.<name>` with an actionable install hint."""
  submodule = clients.CLIENT_MODULES[name]
  try:
    return importlib.import_module(f"{clients.__name__}.{submodule}")
  except ImportError as e:
    raise ValueError(
        f"{requirement} is required for --client={name};"
        f' install "liveav_bench[{extra}]" ({e}).'
    ) from e


def _make_client_factory(
    args: argparse.Namespace,
) -> Callable[[], base.LiveClient]:
  """Returns a verified `LiveClient` factory for `liveav_bench infer`."""
  if args.client == "mock":
    if args.proactive_video or any(
        v is not None
        for v in (
            args.model,
            args.base_url,
            args.system_instruction,
            args.thinking_level,
            args.turn_coverage,
            args.max_image_history,
            args.image_detail,
            args.truncation_retention_ratio,
            args.input_transcription_model,
            args.representation_compact,
        )
    ):
      raise ValueError(
          "--model, --base_url, --system_instruction, --thinking_level,"
          " --proactive_video, --turn_coverage, --max_image_history,"
          " --image_detail, --truncation_retention_ratio,"
          " --input_transcription_model, and --representation_compact are not"
          " supported with --client=mock."
      )
    return mock_client.MockClient

  if args.client == "gemini_live":
    if (
        args.max_image_history is not None
        or args.image_detail is not None
        or args.truncation_retention_ratio is not None
        or args.input_transcription_model is not None
        or args.representation_compact is not None
    ):
      raise ValueError(
          "--max_image_history, --image_detail, --truncation_retention_ratio,"
          " --input_transcription_model, and --representation_compact are not"
          " supported with --client=gemini_live."
      )
    if args.base_url is not None and not args.base_url.strip():
      raise ValueError("base_url must not be empty when provided.")
    gemini_live = _import_client_module("gemini_live", "google-genai", "gemini")
    model = args.model if args.model is not None else gemini_live.DEFAULT_MODEL
    http_options = (
        {"base_url": args.base_url.strip()}
        if args.base_url is not None
        else None
    )
    factory = functools.partial(
        gemini_live.GeminiLiveClient,
        model,
        api_key=_resolve_gemini_api_key(),
        system_instruction=args.system_instruction,
        thinking_level=args.thinking_level,
        proactive_video=args.proactive_video,
        turn_coverage=args.turn_coverage,
        http_options=http_options,
    )
    factory()  # Fail fast on a missing API key or bad settings.
    return factory

  if args.client == "gemini_interactions":
    if (
        args.proactive_video
        or args.turn_coverage is not None
        or args.max_image_history is not None
        or args.image_detail is not None
        or args.truncation_retention_ratio is not None
        or args.input_transcription_model is not None
        or args.representation_compact is not None
    ):
      raise ValueError(
          "--proactive_video, --turn_coverage, --max_image_history,"
          " --image_detail, --truncation_retention_ratio,"
          " --input_transcription_model, and --representation_compact are not"
          " supported with --client=gemini_interactions."
      )
    gemini_interactions = _import_client_module(
        "gemini_interactions", "websockets", "gemini"
    )
    model = (
        args.model
        if args.model is not None
        else gemini_interactions.DEFAULT_MODEL
    )
    factory = functools.partial(
        gemini_interactions.GeminiInteractionsClient,
        model,
        api_key=_resolve_gemini_api_key(),
        base_url=args.base_url,
        system_instruction=args.system_instruction,
        thinking_level=args.thinking_level,
    )
    factory()  # Fail fast on a missing API key or bad settings.
    return factory

  if args.client == "openai_realtime":
    if (
        args.thinking_level is not None
        or args.proactive_video
        or args.turn_coverage is not None
        or args.representation_compact is not None
    ):
      raise ValueError(
          "--thinking_level, --proactive_video, --turn_coverage, and"
          " --representation_compact are not supported with"
          " --client=openai_realtime."
      )
    openai_realtime = _import_client_module(
        "openai_realtime", "websockets", "realtime"
    )
    model = (
        args.model if args.model is not None else openai_realtime.DEFAULT_MODEL
    )
    kwargs: dict[str, Any] = {
        "base_url": args.base_url,
        "system_instruction": args.system_instruction,
    }
    if args.max_image_history is not None:
      kwargs["max_image_history"] = args.max_image_history
    if args.image_detail is not None:
      kwargs["image_detail"] = args.image_detail
    if args.truncation_retention_ratio is not None:
      kwargs["truncation_retention_ratio"] = args.truncation_retention_ratio
    if args.input_transcription_model is not None:
      kwargs["input_transcription_model"] = args.input_transcription_model
    factory = functools.partial(
        openai_realtime.OpenAIRealtimeClient, model, **kwargs
    )
    factory()
    return factory

  if args.client == "qwen_omni":
    if (
        args.thinking_level is not None
        or args.proactive_video
        or args.turn_coverage is not None
        or args.max_image_history is not None
        or args.image_detail is not None
        or args.truncation_retention_ratio is not None
        or args.input_transcription_model is not None
    ):
      raise ValueError(
          "--thinking_level, --proactive_video, --turn_coverage,"
          " --max_image_history, --image_detail, --truncation_retention_ratio,"
          " and --input_transcription_model are not supported with"
          " --client=qwen_omni."
      )
    qwen_omni = _import_client_module("qwen_omni", "websockets", "realtime")
    model = args.model if args.model is not None else qwen_omni.DEFAULT_MODEL
    kwargs = {
        "base_url": args.base_url,
        "system_instruction": args.system_instruction,
    }
    if args.representation_compact is not None:
      kwargs["representation_compact"] = args.representation_compact
    factory = functools.partial(qwen_omni.QwenOmniClient, model, **kwargs)
    factory()
    return factory

  raise ValueError(f"Unknown client {args.client!r}.")


async def _check_connection(client: base.LiveClient) -> None:
  """Opens one live session upfront so bad keys or models fail once."""
  try:
    async with client.connect():
      pass
  except OSError:
    async with client.connect():
      pass


def _infer(args: argparse.Namespace) -> int:
  """Runs `liveav_bench infer` and returns its exit code."""
  if args.num_workers < 1:
    print(
        "Inference failed: --num_workers must be at least 1.", file=sys.stderr
    )
    return _EXIT_ERROR
  try:
    tape_ids = _parse_tape_ids(args.tapes)
    factory = _make_client_factory(args)
    tapes = dataset.load_tapes(args.tapes_dir, tape_ids)
  except validation.FormatError as e:
    print(e, file=sys.stderr)
    return _EXIT_INVALID
  except (OSError, ValueError) as e:
    print(f"Inference failed: {_redact_secret(str(e))}", file=sys.stderr)
    return _EXIT_ERROR
  if not tapes:
    print(
        f"Inference failed: No tape folders found in {args.tapes_dir}.",
        file=sys.stderr,
    )
    return _EXIT_INVALID

  progress = _ProgressPrinter(len(tapes))

  async def _stream() -> list[inference.TapeResult]:
    await _check_connection(factory())
    return await inference.run_inference(
        tapes,
        args.rollouts_dir,
        factory,
        num_workers=args.num_workers,
        skip_existing=args.skip_existing,
        video=not args.no_video,
        on_done=progress.report,
    )

  try:
    results = asyncio.run(_stream())
  except Exception as e:  # pylint: disable=broad-exception-caught
    print(f"Inference failed: {_redact_secret(str(e))}", file=sys.stderr)
    return _EXIT_ERROR
  failed = [r for r in results if r.status != "completed"]
  print(
      f"{len(results) - len(failed)}/{len(results)} tapes completed;"
      f" rollouts in {args.rollouts_dir}."
  )
  return _EXIT_ERROR if failed else 0


def _make_transcriber(args: argparse.Namespace) -> transcription.Transcriber:
  """Constructs and validates the `Transcriber` for `liveav_bench transcribe`."""
  if args.backend == "events":
    if args.model is not None or args.base_url is not None:
      raise ValueError(
          "--model and --base_url are not supported with --backend=events."
      )
    return transcription.EventsTranscriber()
  if args.base_url is not None and not args.base_url.strip():
    raise ValueError("base_url must not be empty when provided.")
  model = (
      args.model
      if args.model is not None
      else transcription.DEFAULT_TRANSCRIBE_MODEL
  )
  api_key = _resolve_gemini_api_key()
  if api_key is None:
    raise transcription.TranscriberConfigError(
        "No Gemini API key: set GEMINI_API_KEY or pass api_key."
    )
  return transcription.GeminiTranscriber(
      model=model,
      api_key=api_key,
      base_url=args.base_url.strip() if args.base_url is not None else None,
  )


def _discover_rollout_tape_ids(
    rollouts_dir: str, tape_ids: Sequence[str] | None
) -> list[str]:
  """Validates `rollouts_dir` and returns non-empty ordered rollout tape ids."""
  problems = validation.validate_rollouts_dir(rollouts_dir, tape_ids)
  present = validation.list_subdirs(rollouts_dir)
  if tape_ids is None:
    validation.raise_if_invalid(problems, f"rollout folders in {rollouts_dir}")
    if not present:
      raise validation.FormatError(
          f"No rollout folders found in {rollouts_dir}."
      )
    return present
  wanted = sorted(set(tape_ids))
  present_set = set(present)
  for tid in wanted:
    if tid not in present_set:
      problems[tid] = ["no rollout folder"]
  validation.raise_if_invalid(problems, f"rollout folders in {rollouts_dir}")
  return wanted


def _transcribe(args: argparse.Namespace) -> int:
  """Runs `liveav_bench transcribe` and returns its exit code."""
  if args.num_workers < 1:
    print(
        "Transcription failed: --num_workers must be at least 1.",
        file=sys.stderr,
    )
    return _EXIT_ERROR
  try:
    tape_ids = _parse_tape_ids(args.tapes)
    transcriber = _make_transcriber(args)
    transcriber.preflight()
    selected_ids = _discover_rollout_tape_ids(args.rollouts_dir, tape_ids)
  except validation.FormatError as e:
    print(e, file=sys.stderr)
    return _EXIT_INVALID
  except Exception as e:  # pylint: disable=broad-exception-caught
    print(f"Transcription failed: {_redact_secret(str(e))}", file=sys.stderr)
    return _EXIT_ERROR

  progress = _ProgressPrinter(len(selected_ids))

  async def _run_transcribe() -> list[transcription.TranscribeResult]:
    try:
      return await transcription.transcribe_rollouts(
          args.rollouts_dir,
          selected_ids,
          transcriber,
          num_workers=args.num_workers,
          skip_existing=args.skip_existing,
          on_done=progress.report,
      )
    finally:
      aclose_fn = getattr(transcriber, "aclose", None)
      if callable(aclose_fn):
        await aclose_fn()

  try:
    results = asyncio.run(_run_transcribe())
  except Exception as e:  # pylint: disable=broad-exception-caught
    print(f"Transcription failed: {_redact_secret(str(e))}", file=sys.stderr)
    return _EXIT_ERROR

  failed = [r for r in results if r.status == "failed"]
  skipped = sum(1 for r in results if r.status == "skipped")
  completed = len(results) - len(failed) - skipped
  print(
      f"{completed}/{len(results)} tapes transcribed ({skipped} skipped,"
      f" {len(failed)} failed); rollouts in {args.rollouts_dir}."
  )
  return _EXIT_ERROR if failed else 0


def _make_judge(args: argparse.Namespace) -> judge_lib.Judge:
  """Constructs and validates the `Judge` for `liveav_bench rate`."""
  if args.judge == "mock":
    if args.judge_model is not None or args.base_url is not None:
      raise ValueError(
          "--judge_model and --base_url are not supported with --judge=mock."
      )
    return judge_lib.MockJudge()
  model = (
      args.judge_model
      if args.judge_model is not None
      else judge_lib.DEFAULT_JUDGE_MODEL
  )
  api_key = _resolve_gemini_api_key()
  if api_key is None:
    raise judge_lib.JudgeConfigError(
        "No Gemini API key: set GEMINI_API_KEY or pass api_key."
    )
  return judge_lib.GeminiJudge(
      model=model,
      api_key=api_key,
      base_url=args.base_url,
  )


def _make_model_vad(args: argparse.Namespace) -> vad_lib.ModelVad:
  """Constructs and validates the `ModelVad` for `liveav_bench rate`."""
  if args.model_vad is not None:
    backend = args.model_vad
  elif args.judge == "mock":
    backend = "energy"
  else:
    backend = vad_lib.DEFAULT_MODEL_VAD_BACKEND
  if backend == "energy":
    if args.model_vad_threshold is not None:
      raise ValueError(
          "--model_vad_threshold is not supported with --model_vad=energy."
      )
    return vad_lib.EnergyModelVad(floor_dbfs=args.model_vad_floor_dbfs)
  if backend == "silero":
    threshold = (
        args.model_vad_threshold
        if args.model_vad_threshold is not None
        else vad_lib.DEFAULT_SILERO_THRESHOLD
    )
    return vad_lib.SileroModelVad(
        floor_dbfs=args.model_vad_floor_dbfs,
        threshold=threshold,
    )
  raise ValueError(f"Unknown model VAD backend {backend!r}.")


def _rate(args: argparse.Namespace) -> int:
  """Runs `liveav_bench rate` and returns its exit code."""
  if args.num_workers < 1:
    print("Rating failed: --num_workers must be at least 1.", file=sys.stderr)
    return _EXIT_ERROR
  if args.max_judge_concurrency < 1:
    print(
        "Rating failed: --max_judge_concurrency must be at least 1.",
        file=sys.stderr,
    )
    return _EXIT_ERROR
  judge: judge_lib.Judge | None = None
  try:
    tape_ids = _parse_tape_ids(args.tapes)
    judge = _make_judge(args)
    model_vad = _make_model_vad(args)
    judge.preflight()
    model_vad.preflight()
    rating.warn_if_unofficial_judge(judge.describe())
    rating.warn_if_unofficial_model_vad(model_vad.describe())
    tapes = dataset.load_tapes(
        args.tapes_dir, tape_ids, check_media=not args.skip_media
    )
  except validation.FormatError as e:
    if judge is not None:
      asyncio.run(judge.aclose())
    print(e, file=sys.stderr)
    return _EXIT_INVALID
  except Exception as e:  # pylint: disable=broad-exception-caught
    if judge is not None:
      asyncio.run(judge.aclose())
    print(f"Rating failed: {_redact_secret(str(e))}", file=sys.stderr)
    return _EXIT_ERROR
  if not tapes:
    asyncio.run(judge.aclose())
    print(
        f"Rating failed: No tape folders found in {args.tapes_dir}.",
        file=sys.stderr,
    )
    return _EXIT_INVALID

  progress = _ProgressPrinter(len(tapes))

  async def _evaluate() -> dict[str, Any]:
    try:
      return await rating.run_rating(
          tapes,
          args.rollouts_dir,
          args.output_dir,
          judge,
          num_workers=args.num_workers,
          max_judge_concurrency=args.max_judge_concurrency,
          skip_existing=args.skip_existing,
          on_done=progress.report_mapping,
          model_vad=model_vad,
      )
    finally:
      await judge.aclose()

  try:
    summary = asyncio.run(_evaluate())
  except validation.FormatError as e:
    print(e, file=sys.stderr)
    return _EXIT_INVALID
  except Exception as e:  # pylint: disable=broad-exception-caught
    print(f"Rating failed: {_redact_secret(str(e))}", file=sys.stderr)
    return _EXIT_ERROR

  print(scoring.format_score_table(summary))
  return _EXIT_ERROR if summary.get("failed_tapes") else 0


def _score(args: argparse.Namespace) -> int:
  """Runs `liveav_bench score` and returns its exit code."""
  try:
    tape_ids = _parse_tape_ids(args.tapes)
  except ValueError as e:
    print(f"Scoring failed: {e}", file=sys.stderr)
    return _EXIT_ERROR
  if args.baseline_ratings_dir is not None:
    return _score_against_baseline(args, tape_ids)
  try:
    summary = rating.score_ratings_dir(args.ratings_dir, tape_ids=tape_ids)
  except validation.FormatError as e:
    print(e, file=sys.stderr)
    return _EXIT_INVALID
  except (OSError, ValueError) as e:
    print(f"Scoring failed: {e}", file=sys.stderr)
    return _EXIT_ERROR

  if args.as_json:
    print(json.dumps(summary, indent=2))
  else:
    print(scoring.format_score_table(summary))
  return 0


def _score_against_baseline(
    args: argparse.Namespace, tape_ids: list[str] | None
) -> int:
  """Prints scorecard differences of `--ratings_dir` against the baseline."""
  try:
    run, _ = validation.load_ratings_dir(args.ratings_dir, tape_ids)
    baseline, _ = validation.load_ratings_dir(
        args.baseline_ratings_dir, tape_ids
    )
    diff = scoring.compare(run, baseline)
  except validation.FormatError as e:
    print(e, file=sys.stderr)
    return _EXIT_INVALID
  except (OSError, ValueError) as e:
    print(f"Scoring failed: {e}", file=sys.stderr)
    return _EXIT_ERROR
  if args.as_json:
    print(json.dumps(diff, indent=2))
  else:
    print(scoring.format_comparison_table(diff))
  return 0


_COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "download": _download,
    "validate": _validate,
    "infer": _infer,
    "transcribe": _transcribe,
    "rate": _rate,
    "score": _score,
}


def main(argv: Sequence[str] | None = None) -> int:
  """Runs the `liveav_bench` command line and returns its exit code."""
  args = parse_args(argv)
  try:
    return _COMMANDS[args.command](args)
  except KeyboardInterrupt:
    print("Interrupted.", file=sys.stderr)
    return 130


if __name__ == "__main__":
  sys.exit(main())
