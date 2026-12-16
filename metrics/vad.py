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

"""Voice activity detectors for model audio in LiveAV-Bench code-timed metrics.

A `ModelVad` flags, per 30 ms frame of mono 16-bit PCM, where the model is
speaking; install one for a scoring run with `timing.model_voice_activity`.
Two backends share the frame grid of `timing.voice_frames`:

-   `EnergyModelVad`: RMS energy above a dBFS floor. Pure stdlib.
-   `SileroModelVad`: the Silero v6 neural detector, gated by the same energy
    floor so audio quieter than the floor never counts as speech. It runs
    `silero_vad.onnx` directly on `onnxruntime` and `numpy`, which are imported
    on first use (never `silero_vad` or `torch`), so importing this module
    stays pure stdlib. Audio at other sample rates is resampled to 16 kHz with
    an anti-aliased windowed-sinc filter.

The model file is the first of: the `model_path` argument, the
`LIVEAV_BENCH_SILERO_ONNX` environment variable, a model bundled with this build
(if any), and `data/silero_vad.onnx` of an installed `silero_vad` package.
`describe()` reports whether the loaded file is the official
`OFFICIAL_SILERO_MODEL_VERSION` weights by SHA-256.
"""

from __future__ import annotations

import array
import dataclasses
import hashlib
import importlib.util
import math
import os
import threading
from typing import Any, Protocol

from liveav_bench.metrics import timing

DEFAULT_MODEL_VAD_BACKEND = "silero"
# Model audio quieter than this (30 ms frame RMS, dBFS) is never speech.
DEFAULT_MODEL_VAD_FLOOR_DBFS = -45.0
DEFAULT_SILERO_THRESHOLD = 0.5
OFFICIAL_SILERO_MODEL_VERSION = "silero_vad_v6.2"
OFFICIAL_SILERO_ONNX_SHA256 = (
    "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
)

_SILERO_ONNX_ENV = "LIVEAV_BENCH_SILERO_ONNX"
_INSTALL_HINT = 'install "liveav_bench[vad]"'

# Frame grid of `timing.voice_frames`.
_FRAME_MS = 30
# Silero v6 at 16 kHz: 512-sample chunks, each preceded by the last 64 samples
# of the previous chunk, with a recurrent state carried between chunks.
_SILERO_RATE = 16000
_CHUNK_SAMPLES = 512
_CONTEXT_SAMPLES = 64
_STATE_SHAPE = (2, 1, 128)

# Windowed-sinc resampler: sinc zero crossings kept on each side, the passband
# edge as a fraction of the lower Nyquist rate, and the most filter taps
# evaluated at once (bounds memory regardless of audio length).
_RESAMPLE_HALF_WIDTH = 16
_RESAMPLE_ROLLOFF = 0.9
_RESAMPLE_BLOCK_TAPS = 1 << 18


class VadConfigError(ValueError):
  """A model voice activity detector is misconfigured or cannot be loaded."""


class ModelVad(Protocol):
  """Voice activity detector for model audio (a `timing.VoiceActivityFn`)."""

  def preflight(self) -> None:
    """Loads what the detector needs, so a bad setup fails before scoring.

    Raises:
      VadConfigError: If a dependency or the model is missing.
    """

  def describe(self) -> dict[str, Any]:
    """Returns the JSON-serializable settings that identify the detector."""

  def __call__(self, samples: array.array[int], sample_rate: int) -> list[bool]:
    """Returns one voiced flag per complete 30 ms frame of `samples`."""


def _check_floor_dbfs(floor_dbfs: float) -> None:
  if (
      isinstance(floor_dbfs, bool)
      or not isinstance(floor_dbfs, (int, float))
      or not math.isfinite(floor_dbfs)
  ):
    raise VadConfigError(f"floor_dbfs must be finite, got {floor_dbfs!r}")


@dataclasses.dataclass(frozen=True)
class EnergyModelVad:
  """Flags 30 ms frames whose RMS energy exceeds a dBFS floor.

  Attributes:
    floor_dbfs: RMS level in dBFS a frame must exceed to count as voiced.
  """

  floor_dbfs: float = DEFAULT_MODEL_VAD_FLOOR_DBFS

  def __post_init__(self) -> None:
    _check_floor_dbfs(self.floor_dbfs)

  def preflight(self) -> None:
    """Does nothing: the energy threshold has nothing to load."""

  def describe(self) -> dict[str, Any]:
    """Returns the backend name and floor."""
    return {"backend": "energy", "floor_dbfs": float(self.floor_dbfs)}

  def __call__(self, samples: array.array[int], sample_rate: int) -> list[bool]:
    """Returns `timing.voice_frames` of `samples` at `floor_dbfs`."""
    return timing.voice_frames(
        samples, sample_rate, threshold_dbfs=self.floor_dbfs
    )


@dataclasses.dataclass(frozen=True)
class _SileroRuntime:
  """A loaded Silero model.

  Attributes:
    np: The `numpy` module.
    session: `onnxruntime.InferenceSession` of the model.
    model_sha256: Hex SHA-256 of the model file the session was built from.
  """

  np: Any
  session: Any
  model_sha256: str


def _existing_model(path: str, source: str) -> str:
  if not os.path.isfile(path):
    raise VadConfigError(f"Silero model {path!r} ({source}) is not a file.")
  return path


def _installed_model_path() -> str | None:
  """Returns the model of an installed `silero_vad`, without importing it."""
  try:
    spec = importlib.util.find_spec("silero_vad")
  except ValueError:  # A `silero_vad` already in `sys.modules` has no spec.
    return None
  if spec is None:
    return None
  for location in spec.submodule_search_locations or ():
    path = os.path.join(location, "data", "silero_vad.onnx")
    if os.path.isfile(path):
      return path
  return None


def _bundled_model_path() -> str | None:
  """Returns the model shipped with this build, if any."""
  return None


def _resolve_model_path(model_path: str | None) -> str:
  """Returns the Silero ONNX file to load (see the module docstring)."""
  if model_path is not None:
    return _existing_model(model_path, "model_path")
  env_path = os.environ.get(_SILERO_ONNX_ENV)
  if env_path:
    return _existing_model(env_path, _SILERO_ONNX_ENV)
  path = _bundled_model_path() or _installed_model_path()
  if path is None:
    raise VadConfigError(
        "No silero_vad.onnx found for the silero model VAD: pass model_path,"
        f" set {_SILERO_ONNX_ENV}, or {_INSTALL_HINT}."
    )
  return path


def _load_silero_runtime(model_path: str | None) -> _SileroRuntime:
  """Imports the optional dependencies and loads the Silero model."""
  try:
    # pylint: disable=g-import-not-at-top
    import numpy as np
    import onnxruntime  # pyrefly: ignore[missing-import]
    # pylint: enable=g-import-not-at-top
  except ImportError as e:
    raise VadConfigError(
        f"The silero model VAD needs numpy and onnxruntime ({e!r}):"
        f" {_INSTALL_HINT}, or use the energy backend."
    ) from e
  try:
    with open(_resolve_model_path(model_path), "rb") as f:
      model = f.read()
    options = onnxruntime.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    # Built from the hashed bytes, so `model_sha256` names what actually runs.
    session = onnxruntime.InferenceSession(
        model, sess_options=options, providers=["CPUExecutionProvider"]
    )
  except VadConfigError:
    raise
  except Exception as e:  # pylint: disable=broad-exception-caught
    raise VadConfigError(
        f"Failed to load Silero ONNX model: {type(e).__name__}: {e}"
    ) from e
  return _SileroRuntime(
      np=np, session=session, model_sha256=hashlib.sha256(model).hexdigest()
  )


def _sinc_kernels(np: Any, shifts: Any, offsets: Any, cutoff: float) -> Any:
  """Returns unit-gain Hann-windowed sinc filters, one row per shift.

  Args:
    np: The `numpy` module.
    shifts: `(n,)` distances in `[0, 1)` input samples from the input sample at
      or before each output instant to that instant.
    offsets: `(taps,)` integer tap positions relative to that input sample.
    cutoff: Passband edge as a fraction of the input Nyquist rate.

  Returns:
    `(n, taps)` float64 filter weights; each row sums to 1.
  """
  x = offsets[None, :] - shifts[:, None]
  support = _RESAMPLE_HALF_WIDTH / cutoff
  window = np.where(
      np.abs(x) < support, 0.5 + 0.5 * np.cos(np.pi * x / support), 0.0
  )
  kernels = np.sinc(cutoff * x) * window
  return kernels / kernels.sum(axis=1, keepdims=True)


def _resample_to_16k(
    np: Any, samples: array.array[int], sample_rate: int
) -> Any:
  """Returns `samples` as float32 in `[-1, 1)` at 16 kHz.

  Audio already at 16 kHz is only scaled by `1 / 32768`. Other rates go
  through a Hann-windowed sinc low-pass (`_RESAMPLE_HALF_WIDTH` zero crossings
  per side, passband up to `_RESAMPLE_ROLLOFF` of the lower Nyquist rate)
  evaluated at each output instant `j * sample_rate / 16000`, which
  anti-aliases when downsampling. Samples outside the input count as zero.

  Args:
    np: The `numpy` module.
    samples: Mono 16-bit signed integer PCM samples.
    sample_rate: Sampling rate of `samples` in Hz (`> 0`).

  Returns:
    `(ceil(len(samples) * 16000 / sample_rate),)` float32 array.
  """
  audio = np.asarray(samples, dtype=np.float32) / np.float32(32768.0)
  if sample_rate == _SILERO_RATE:
    return audio
  divisor = math.gcd(sample_rate, _SILERO_RATE)
  up = _SILERO_RATE // divisor
  down = sample_rate // divisor
  cutoff = min(1.0, _SILERO_RATE / sample_rate) * _RESAMPLE_ROLLOFF
  reach = math.ceil(_RESAMPLE_HALF_WIDTH / cutoff)
  # Output `j` sits `phase / up` past input sample `base`, with
  # `base, phase = divmod(j * down, up)`; taps beyond `reach` weigh zero.
  offsets = np.arange(1 - reach, reach + 1)
  padded = np.zeros(len(audio) + 2 * reach, dtype=np.float32)
  padded[reach : reach + len(audio)] = audio
  n_out = -(-len(audio) * _SILERO_RATE // sample_rate)
  out = np.empty(n_out, dtype=np.float32)
  block = max(1, _RESAMPLE_BLOCK_TAPS // len(offsets))
  for start in range(0, n_out, block):
    stop = min(start + block, n_out)
    base, phase = np.divmod(np.arange(start, stop, dtype=np.int64) * down, up)
    # Only `up` distinct phases exist, so few filters serve a whole block.
    phases, kernel_of = np.unique(phase, return_inverse=True)
    kernels = _sinc_kernels(np, phases / up, offsets, cutoff)
    taps = padded[base[:, None] + (offsets + reach)[None, :]]
    out[start:stop] = np.einsum("ij,ij->i", taps, kernels[kernel_of])
  return out


def _speech_probabilities(runtime: _SileroRuntime, audio: Any) -> list[float]:
  """Returns the Silero speech probability of each 512-sample chunk.

  Args:
    runtime: The loaded model.
    audio: `(n,)` float32 audio at 16 kHz; a trailing partial chunk is
      zero-padded.

  Returns:
    `ceil(n / 512)` probabilities in `[0, 1]`. The recurrent state and context
    start from zeros and stay local to the call.
  """
  np = runtime.np
  n_chunks = -(-len(audio) // _CHUNK_SAMPLES)
  padded = np.zeros((1, n_chunks * _CHUNK_SAMPLES), dtype=np.float32)
  padded[0, : len(audio)] = audio
  state = np.zeros(_STATE_SHAPE, dtype=np.float32)
  context = np.zeros((1, _CONTEXT_SAMPLES), dtype=np.float32)
  rate = np.array(_SILERO_RATE, dtype=np.int64)
  probabilities = []
  for start in range(0, padded.shape[1], _CHUNK_SAMPLES):
    chunk = padded[:, start : start + _CHUNK_SAMPLES]
    window = np.concatenate([context, chunk], axis=1)
    output, state = runtime.session.run(
        None, {"input": window, "state": state, "sr": rate}
    )
    context = window[:, -_CONTEXT_SAMPLES:]
    probabilities.append(float(np.asarray(output).reshape(-1)[0]))
  return probabilities


class SileroModelVad:
  """Flags 30 ms frames the Silero v6 model hears as speech above a floor.

  A frame is voiced when its RMS energy exceeds `floor_dbfs` and a Silero
  chunk overlapping it has speech probability of at least `threshold`.
  Instances are safe to share between threads and to call concurrently: the
  model loads once, and each call runs with its own recurrent state.

  Attributes:
    floor_dbfs: RMS level in dBFS a frame must exceed to count as voiced.
    threshold: Silero speech probability in `(0, 1]` a chunk must reach.
    model_path: `silero_vad.onnx` to load, or None to look it up (see the module
      docstring).
  """

  def __init__(
      self,
      floor_dbfs: float = DEFAULT_MODEL_VAD_FLOOR_DBFS,
      threshold: float = DEFAULT_SILERO_THRESHOLD,
      model_path: str | None = None,
  ) -> None:
    """Checks the settings; the model loads on `preflight()` or first use.

    Args:
      floor_dbfs: See the class attributes.
      threshold: See the class attributes.
      model_path: See the class attributes.

    Raises:
      VadConfigError: If `floor_dbfs` is not finite or `threshold` is outside
        `(0, 1]`.
    """
    _check_floor_dbfs(floor_dbfs)
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not 0.0 < threshold <= 1.0
    ):  # Also rejects NaN.
      raise VadConfigError(f"threshold must be in (0, 1], got {threshold!r}")
    self.floor_dbfs = float(floor_dbfs)
    self.threshold = float(threshold)
    self.model_path = model_path
    self._lock = threading.Lock()
    self._runtime: _SileroRuntime | None = None

  def _loaded(self) -> _SileroRuntime:
    with self._lock:
      if self._runtime is None:
        self._runtime = _load_silero_runtime(self.model_path)
      return self._runtime

  def preflight(self) -> None:
    """Loads `numpy`, `onnxruntime`, and the model, once.

    Raises:
      VadConfigError: If a dependency or the model file is missing.
    """
    self._loaded()

  def describe(self) -> dict[str, Any]:
    """Returns the backend name, settings, and model provenance.

    Loads the model if needed, so the provenance is that of the file in use:
    `model_version` is `OFFICIAL_SILERO_MODEL_VERSION` when its SHA-256 is
    `OFFICIAL_SILERO_ONNX_SHA256`, else `"custom"` with the digest under
    `model_sha256`.

    Raises:
      VadConfigError: If a dependency or the model file is missing.
    """
    digest = self._loaded().model_sha256
    settings = {
        "backend": "silero",
        "floor_dbfs": self.floor_dbfs,
        "threshold": self.threshold,
    }
    if digest == OFFICIAL_SILERO_ONNX_SHA256:
      return {**settings, "model_version": OFFICIAL_SILERO_MODEL_VERSION}
    return {**settings, "model_version": "custom", "model_sha256": digest}

  def __call__(self, samples: array.array[int], sample_rate: int) -> list[bool]:
    """Detects model speech per 30 ms frame.

    Args:
      samples: Mono 16-bit signed integer PCM samples.
      sample_rate: Sampling rate of `samples` in Hz (`> 0`).

    Returns:
      One flag per complete 30 ms frame, on the `timing.voice_frames` grid
      (`[]` for less than one frame of audio).

    Raises:
      ValueError: If `sample_rate <= 0` or a 30 ms frame has zero samples.
      VadConfigError: If a dependency or the model file is missing.
    """
    runtime = self._loaded()
    above_floor = timing.voice_frames(
        samples, sample_rate, threshold_dbfs=self.floor_dbfs
    )
    if not any(above_floor):  # Nothing for the model to confirm.
      return above_floor
    audio = _resample_to_16k(runtime.np, samples, sample_rate)
    speech = [
        probability >= self.threshold
        for probability in _speech_probabilities(runtime, audio)
    ]
    frame_samples = sample_rate * _FRAME_MS // 1000
    voiced = []
    for idx, is_above_floor in enumerate(above_floor):
      # The 16 kHz samples, then chunks, covering this frame's time span.
      first = idx * frame_samples * _SILERO_RATE // sample_rate
      last = min(
          ((idx + 1) * frame_samples * _SILERO_RATE - 1) // sample_rate,
          len(audio) - 1,
      )
      chunks = speech[first // _CHUNK_SAMPLES : last // _CHUNK_SAMPLES + 1]
      voiced.append(is_above_floor and any(chunks))
    return voiced
