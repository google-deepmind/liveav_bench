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

"""Shared helpers for WebSocket-based realtime live clients."""

from __future__ import annotations

import array
import base64
from collections.abc import AsyncIterator, Iterator, Mapping
import contextlib
import json
import sys
from typing import Any
from urllib import parse as urllib_parse

from websockets import exceptions as ws_exceptions

from liveav_bench import media

_BYTES_PER_SAMPLE = 2
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

TRANSIENT_WS_CLOSE_CODES = frozenset({
    1000,
    1001,
    1005,
    1006,
    1011,
    1012,
    1013,
    1014,
})

# Default maximum incoming WebSocket message size (64 MiB).
MAX_WS_MESSAGE_BYTES = 64 * 1024 * 1024


def resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
  """Resamples little-endian mono 16-bit PCM bytes between sample rates.

  Args:
    pcm: Input 16-bit signed little-endian mono PCM bytes.
    src_rate: Input sample rate in Hz (must be positive).
    dst_rate: Target sample rate in Hz (must be positive).

  Returns:
    Resampled little-endian mono 16-bit PCM bytes.

  Raises:
    ValueError: If `pcm` has an odd byte length or either sample rate is not
      positive.
  """
  if src_rate <= 0 or dst_rate <= 0:
    raise ValueError(
        f"Sample rates must be positive, got {src_rate} -> {dst_rate}."
    )
  if len(pcm) % _BYTES_PER_SAMPLE != 0:
    raise ValueError(
        f"16-bit PCM byte length must be even, got {len(pcm)} bytes."
    )
  if not pcm or src_rate == dst_rate:
    return pcm
  samples = array.array("h")
  samples.frombytes(pcm)
  if sys.byteorder == "big":
    samples.byteswap()
  out = media.resample(samples, src_rate, dst_rate)
  if sys.byteorder == "big":
    out.byteswap()
  return out.tobytes()


def redact_ws_url(url: str) -> str:
  """Returns `url` without query parameters, fragments, or userinfo."""
  parsed = urllib_parse.urlsplit(url)
  host = parsed.hostname or ""
  if ":" in host and not host.startswith("["):
    host = f"[{host}]"
  try:
    port = parsed.port
  except ValueError:
    port = None
  netloc = f"{host}:{port}" if port is not None else host
  return urllib_parse.urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def validate_ws_url(base_url: str) -> str:
  """Validates and returns a stripped `ws://` or `wss://` endpoint URL."""
  cleaned = base_url.strip()
  if not cleaned:
    raise ValueError("base_url must not be empty.")
  parsed = urllib_parse.urlsplit(cleaned)
  if parsed.scheme not in ("ws", "wss") or not parsed.hostname:
    raise ValueError(
        "base_url must be a ws:// or wss:// URL with a host, got"
        f" {redact_ws_url(cleaned)!r}."
    )
  try:
    _ = parsed.port
  except ValueError as e:
    raise ValueError(
        f"base_url has an invalid port in {redact_ws_url(cleaned)!r}."
    ) from e
  if parsed.fragment:
    raise ValueError(
        f"base_url must not include a fragment in {redact_ws_url(cleaned)!r}."
    )
  return cleaned


def is_loopback_ws_url(url: str) -> bool:
  """Returns whether `url` targets a local loopback host."""
  host = (urllib_parse.urlsplit(url).hostname or "").lower()
  return host in _LOOPBACK_HOSTS


def build_ws_url(base_url: str, model: str) -> str:
  """Returns `base_url` with `model` set as a query parameter."""
  cleaned = validate_ws_url(base_url)
  parsed = urllib_parse.urlsplit(cleaned)
  params = [
      (k, v)
      for k, v in urllib_parse.parse_qsl(parsed.query, keep_blank_values=True)
      if k != "model"
  ]
  params.append(("model", model))
  return urllib_parse.urlunsplit((
      parsed.scheme,
      parsed.netloc,
      parsed.path,
      urllib_parse.urlencode(params),
      "",
  ))


def decode_pcm16_base64(delta: str) -> bytes:
  """Decodes a base64 16-bit PCM delta, rejecting malformed or odd data."""
  try:
    pcm = base64.b64decode(delta, validate=True)
  except ValueError as e:
    raise ValueError(f"Invalid base64 audio delta: {e}") from e
  if len(pcm) % _BYTES_PER_SAMPLE != 0:
    raise ValueError(
        f"16-bit PCM audio delta must have even byte length, got {len(pcm)}."
    )
  return pcm


@contextlib.contextmanager
def translate_ws_errors() -> Iterator[None]:
  """Maps transient WebSocket transport errors to `ConnectionError`."""
  try:
    yield
  except ws_exceptions.ConnectionClosed as e:
    if e.rcvd is not None and e.rcvd.code not in TRANSIENT_WS_CLOSE_CODES:
      raise
    raise ConnectionError(str(e)) from e
  except ws_exceptions.InvalidStatus as e:
    status = e.response.status_code
    if status in (408, 429) or status >= 500:
      raise ConnectionError(str(e)) from e
    raise
  except ws_exceptions.InvalidMessage as e:
    raise ConnectionError(str(e)) from e
  except ws_exceptions.WebSocketException as e:
    if isinstance(e, ws_exceptions.InvalidURI):
      raise ValueError(
          f"{redact_ws_url(e.uri)} isn't a valid URI: {e.msg}"
      ) from None
    raise


async def iter_json_messages(ws: Any) -> AsyncIterator[Mapping[str, Any]]:
  """Yields decoded JSON object frames from an async WebSocket connection."""
  with translate_ws_errors():
    async for raw in ws:
      if isinstance(raw, (bytes, bytearray)):
        try:
          text = raw.decode("utf-8")
        except UnicodeDecodeError as e:
          raise ValueError(f"Invalid UTF-8 WebSocket frame: {e}") from e
      elif isinstance(raw, str):
        text = raw
      else:
        continue
      try:
        payload = json.loads(text)
      except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON WebSocket frame: {e}") from e
      if isinstance(payload, Mapping):
        yield payload


def nonneg_int(value: Any) -> int | None:
  """Returns `value` if it is a non-boolean `int >= 0`, else `None`."""
  if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
    return value
  return None


def parse_openai_style_usage(
    usage: Mapping[str, Any],
    *,
    provider: str,
    model: str | None = None,
    response_id: str | None = None,
    cumulative: bool = False,
) -> dict[str, Any]:
  """Normalizes an OpenAI-style `usage` object into flat `events.jsonl` fields.

  Accepts both singular (`input_token_details`, `output_token_details`) and
  plural (`input_tokens_details`, `output_tokens_details`) breakdown keys so it
  works across OpenAI Realtime GA and compatible providers. Absent keys are
  omitted rather than defaulted to zero.

  Args:
    usage: Raw `usage` mapping from a server event.
    provider: Short provider tag, e.g. `"openai"`.
    model: Optional model identifier to record.
    response_id: Optional response identifier for deduplication.
    cumulative: Whether counts are running session totals (`True`) or per-turn
      counts (`False`).

  Returns:
    A flat dictionary ready for `ServerEvent(base.USAGE, data=...)`, or `{}` if
    no non-negative integer token counts are present.
  """
  counts: dict[str, Any] = {}
  for src, dst in (
      ("input_tokens", "input_tokens"),
      ("output_tokens", "output_tokens"),
      ("total_tokens", "total_tokens"),
      ("cached_tokens", "cached_input_tokens"),
      ("cached_input_tokens", "cached_input_tokens"),
  ):
    val = nonneg_int(usage.get(src))
    if val is not None:
      counts[dst] = val

  in_details = usage.get("input_token_details")
  if not isinstance(in_details, Mapping):
    in_details = usage.get("input_tokens_details")
  if isinstance(in_details, Mapping):
    for src, dst in (
        ("text_tokens", "input_text_tokens"),
        ("audio_tokens", "input_audio_tokens"),
        ("image_tokens", "input_image_tokens"),
        ("video_tokens", "input_video_tokens"),
        ("cached_tokens", "cached_input_tokens"),
    ):
      val = nonneg_int(in_details.get(src))
      if val is not None:
        counts[dst] = val
    cached = in_details.get("cached_tokens_details")
    if not isinstance(cached, Mapping):
      cached = in_details.get("cached_token_details")
    if isinstance(cached, Mapping):
      for src, dst in (
          ("text_tokens", "cached_input_text_tokens"),
          ("audio_tokens", "cached_input_audio_tokens"),
          ("image_tokens", "cached_input_image_tokens"),
          ("video_tokens", "cached_input_video_tokens"),
      ):
        val = nonneg_int(cached.get(src))
        if val is not None:
          counts[dst] = val

  out_details = usage.get("output_token_details")
  if not isinstance(out_details, Mapping):
    out_details = usage.get("output_tokens_details")
  if isinstance(out_details, Mapping):
    for src, dst in (
        ("text_tokens", "output_text_tokens"),
        ("audio_tokens", "output_audio_tokens"),
        ("reasoning_tokens", "output_reasoning_tokens"),
    ):
      val = nonneg_int(out_details.get(src))
      if val is not None:
        counts[dst] = val
    # OpenAI Realtime reports `reasoning_tokens` as a subset of `text_tokens`
    # (`text_tokens + audio_tokens == output_tokens`). Make output modality
    # buckets disjoint so downstream cost calculators do not double-bill.
    out_total = counts.get("output_tokens")
    out_text = counts.get("output_text_tokens")
    out_audio = counts.get("output_audio_tokens", 0)
    out_reasoning = counts.get("output_reasoning_tokens")
    if (
        out_total is not None
        and out_text is not None
        and out_reasoning is not None
        and out_reasoning > 0
        and out_text >= out_reasoning
        and out_text + out_audio == out_total
    ):
      counts["output_text_tokens"] = out_text - out_reasoning

  if not counts:
    return {}
  result: dict[str, Any] = {"provider": provider, "cumulative": cumulative}
  if model:
    result["model"] = model
  if response_id:
    result["response_id"] = response_id
  result.update(counts)
  return result
