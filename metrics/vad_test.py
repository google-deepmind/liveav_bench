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

"""Tests for LiveAV-Bench model-audio voice activity detectors."""

from __future__ import annotations

import array
from collections.abc import Callable, Sequence
import concurrent.futures
import hashlib
import importlib.util
import math
import os
import sys
import types
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import audio_io
from liveav_bench.metrics import timing
from liveav_bench.metrics import vad

# Importing `vad` must not load its optional dependencies.
_ONNXRUNTIME_LOADED_BY_VAD_IMPORT = "onnxruntime" in sys.modules

# pylint: disable=g-import-not-at-top
try:
  import numpy as np
except ImportError:  # `numpy` is an optional dependency.
  np = cast(Any, None)
# pylint: enable=g-import-not-at-top

# Whether a missing Silero model, dependency, or speech recording fails the
# real-model tests instead of skipping them.
_REQUIRE_REAL_MODEL = False

_SPEECH_WAV_ENV = "LIVEAV_BENCH_SILERO_TEST_WAV"
_SILERO_RATE = 16000
_CHUNK = 512
_CONTEXT = 64
_SUPPORTED_RATES = (
    ("rate_16khz", 16000),
    ("rate_24khz", 24000),
    ("rate_48khz", 48000),
    ("rate_22050hz", 22050),
)


def _frame_samples(sample_rate: int) -> int:
  return sample_rate * 30 // 1000


def _tone(
    n_samples: int, sample_rate: int, hz: float = 440.0, amplitude: int = 8000
) -> array.array[int]:
  step = 2.0 * math.pi * hz / sample_rate
  return array.array(
      "h", (round(amplitude * math.sin(step * i)) for i in range(n_samples))
  )


def _square(n_samples: int, amplitude: int) -> list[int]:
  """A square wave whose RMS level is `amplitude`."""
  return [amplitude if i % 2 == 0 else -amplitude for i in range(n_samples)]


def _speech_wav_path() -> str | None:
  """Returns a mono 16-bit WAV of speech for the real-model tests, if any."""
  path = os.environ.get(_SPEECH_WAV_ENV)
  return path


class _FakeSession:
  """In-memory stand-in for `onnxruntime.InferenceSession`.

  Scores each chunk with `probability(chunk_index, chunk)` and, like Silero,
  threads a recurrent state through the caller: `state[0, 0, 0]` counts the
  chunks of the current call, so state shared between calls shows up as chunk
  indices that do not restart at 0.
  """

  def __init__(
      self,
      probability: Callable[[int, Any], float],
      model: bytes,
      sess_options: Any,
      providers: Sequence[str],
  ):
    self._probability = probability
    self.model = model
    self.sess_options = sess_options
    self.providers = providers
    self.windows: list[Any] = []

  def run(self, output_names: None, feeds: dict[str, Any]) -> list[Any]:
    del output_names
    window, state, rate = feeds["input"], feeds["state"], feeds["sr"]
    if (window.shape, window.dtype) != ((1, _CONTEXT + _CHUNK), np.float32):
      raise AssertionError(f"bad input {window.shape} {window.dtype}")
    if (state.shape, state.dtype) != ((2, 1, 128), np.float32):
      raise AssertionError(f"bad state {state.shape} {state.dtype}")
    if (rate.dtype, int(rate)) != (np.int64, _SILERO_RATE):
      raise AssertionError(f"bad sr {rate!r}")
    self.windows.append(window.copy())
    index = int(state[0, 0, 0])
    probability = self._probability(index, window[0, _CONTEXT:])
    return [np.array([[probability]], dtype=np.float32), state + 1.0]


class _FakeOnnxruntime(types.ModuleType):
  """In-memory `onnxruntime` whose sessions are `_FakeSession`s."""

  def __init__(self, probability: Callable[[int, Any], float]):
    super().__init__("onnxruntime")
    self._probability = probability
    self.sessions: list[_FakeSession] = []

  # pylint: disable=invalid-name
  def SessionOptions(self) -> types.SimpleNamespace:
    return types.SimpleNamespace(inter_op_num_threads=0, intra_op_num_threads=0)

  def InferenceSession(
      self, model: bytes, sess_options: Any, providers: Sequence[str]
  ) -> _FakeSession:
    session = _FakeSession(self._probability, model, sess_options, providers)
    self.sessions.append(session)
    return session

  # pylint: enable=invalid-name


def _always(probability: float) -> Callable[[int, Any], float]:
  return lambda index, chunk: probability


def _chunk_has_energy(index: int, chunk: Any) -> float:
  del index
  return float(np.sqrt(np.mean(chunk * chunk)) > 1e-3)


def _reference_resample(
    samples: Sequence[int], sample_rate: int
) -> list[float]:
  """Evaluates the documented windowed-sinc resampler one tap at a time."""
  cutoff = min(1.0, _SILERO_RATE / sample_rate) * 0.9
  support = 16 / cutoff
  out = []
  for j in range(math.ceil(len(samples) * _SILERO_RATE / sample_rate)):
    center = j * sample_rate / _SILERO_RATE
    total = 0.0
    gain = 0.0
    for k in range(math.floor(center - support), math.ceil(center + support)):
      x = k - center
      if abs(x) >= support:
        continue
      sinc = (
          1.0
          if x == 0
          else (math.sin(math.pi * cutoff * x) / (math.pi * cutoff * x))
      )
      weight = sinc * (0.5 + 0.5 * math.cos(math.pi * x / support))
      gain += weight
      if 0 <= k < len(samples):
        total += weight * samples[k] / 32768.0
    out.append(total / gain)
  return out


class EnergyModelVadTest(parameterized.TestCase):

  def test_importing_vad_does_not_load_onnxruntime(self):
    self.assertFalse(_ONNXRUNTIME_LOADED_BY_VAD_IMPORT)

  def test_defaults(self):
    self.assertEqual(vad.DEFAULT_MODEL_VAD_BACKEND, "silero")
    self.assertEqual(vad.DEFAULT_MODEL_VAD_FLOOR_DBFS, -45.0)
    self.assertEqual(vad.DEFAULT_SILERO_THRESHOLD, 0.5)
    self.assertEqual(vad.EnergyModelVad().floor_dbfs, -45.0)

  @parameterized.named_parameters(
      ("default_floor", {}, [True, False, False]),
      ("floor_below_hiss", {"floor_dbfs": -60.0}, [True, True, False]),
      ("floor_above_speech", {"floor_dbfs": -10.0}, [False, False, False]),
  )
  def test_flags_frames_above_floor(
      self, kwargs: dict[str, Any], expected: list[bool]
  ):
    # Frames at -30.3, -50.3, and -70.3 dBFS RMS, then a partial frame.
    samples = array.array(
        "h",
        _square(720, 1000)
        + _square(720, 100)
        + _square(720, 10)
        + _square(300, 1000),
    )
    detector = vad.EnergyModelVad(**kwargs)

    detector.preflight()

    self.assertEqual(detector(samples, 24000), expected)

  def test_describe(self):
    self.assertEqual(
        vad.EnergyModelVad(floor_dbfs=-50).describe(),
        {"backend": "energy", "floor_dbfs": -50.0},
    )

  @parameterized.named_parameters(
      ("nan", math.nan),
      ("inf", math.inf),
      ("negative_inf", -math.inf),
  )
  def test_rejects_non_finite_floor(self, floor_dbfs: float):
    with self.assertRaisesRegex(vad.VadConfigError, "floor_dbfs"):
      vad.EnergyModelVad(floor_dbfs=floor_dbfs)


class SileroModelVadConfigTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("nan_floor", {"floor_dbfs": math.nan}, "floor_dbfs"),
      ("inf_floor", {"floor_dbfs": -math.inf}, "floor_dbfs"),
      ("zero_threshold", {"threshold": 0.0}, "threshold"),
      ("negative_threshold", {"threshold": -0.5}, "threshold"),
      ("threshold_above_one", {"threshold": 1.01}, "threshold"),
      ("nan_threshold", {"threshold": math.nan}, "threshold"),
  )
  def test_rejects_invalid_settings(
      self, kwargs: dict[str, Any], expected_regex: str
  ):
    with self.assertRaisesRegex(vad.VadConfigError, expected_regex):
      vad.SileroModelVad(**kwargs)

  def test_config_error_is_a_value_error(self):
    self.assertTrue(issubclass(vad.VadConfigError, ValueError))

  @parameterized.named_parameters(
      ("onnxruntime", "onnxruntime"),
      ("numpy", "numpy"),
  )
  def test_missing_dependency_raises_with_install_hint(self, module: str):
    model_path = self.create_tempfile(content="model").full_path
    detector = vad.SileroModelVad(model_path=model_path)
    samples = array.array("h", [8000] * 1600)

    with mock.patch.dict(sys.modules, {module: None}):
      for use in (
          detector.preflight,
          detector.describe,
          lambda: detector(samples, 16000),
      ):
        with self.assertRaisesRegex(
            vad.VadConfigError, r'install "liveav_bench\[vad\]"'
        ):
          use()


@absltest.skipIf(
    np is None and not _REQUIRE_REAL_MODEL, "numpy is not installed"
)
class SileroModelVadFakeRuntimeTest(parameterized.TestCase):
  """`SileroModelVad` on an in-memory `onnxruntime`."""

  def setUp(self):
    super().setUp()
    # Keep the model lookup independent of the environment of the test run.
    environ = self.enter_context(mock.patch.dict(os.environ))
    environ.pop("LIVEAV_BENCH_SILERO_ONNX", None)

  def _install_onnxruntime(
      self, probability: Callable[[int, Any], float] = _always(1.0)
  ) -> _FakeOnnxruntime:
    fake = _FakeOnnxruntime(probability)
    self.enter_context(mock.patch.dict(sys.modules, {"onnxruntime": fake}))
    return fake

  def _model_path(self, content: bytes = b"a silero model") -> str:
    return self.create_tempfile(content=content, mode="wb").full_path

  def _model_input(self, samples: array.array[int], sample_rate: int) -> Any:
    """Returns the 16 kHz audio the model is fed for `samples`."""
    fake = self._install_onnxruntime()
    vad.SileroModelVad(model_path=self._model_path())(samples, sample_rate)
    return np.concatenate(
        [window[0, _CONTEXT:] for window in fake.sessions[0].windows]
    )

  def test_preflight_loads_one_single_threaded_cpu_session(self):
    fake = self._install_onnxruntime()
    detector = vad.SileroModelVad(model_path=self._model_path(b"weights"))

    detector.preflight()
    detector.preflight()
    detector.describe()
    detector(_tone(1600, 16000), 16000)

    self.assertLen(fake.sessions, 1)
    session = fake.sessions[0]
    self.assertEqual(session.model, b"weights")
    self.assertEqual(session.providers, ["CPUExecutionProvider"])
    self.assertEqual(
        (
            session.sess_options.inter_op_num_threads,
            session.sess_options.intra_op_num_threads,
        ),
        (1, 1),
    )

  def test_describe_reports_custom_model_digest(self):
    self._install_onnxruntime()
    detector = vad.SileroModelVad(
        floor_dbfs=-50, threshold=0.7, model_path=self._model_path(b"tuned")
    )

    self.assertEqual(
        detector.describe(),
        {
            "backend": "silero",
            "floor_dbfs": -50.0,
            "threshold": 0.7,
            "model_version": "custom",
            "model_sha256": hashlib.sha256(b"tuned").hexdigest(),
        },
    )

  def test_describe_reports_official_version_on_digest_match(self):
    self._install_onnxruntime()
    self.enter_context(
        mock.patch.object(
            vad,
            "OFFICIAL_SILERO_ONNX_SHA256",
            hashlib.sha256(b"official").hexdigest(),
        )
    )
    detector = vad.SileroModelVad(model_path=self._model_path(b"official"))

    self.assertEqual(
        detector.describe(),
        {
            "backend": "silero",
            "floor_dbfs": -45.0,
            "threshold": 0.5,
            "model_version": "silero_vad_v6.2",
        },
    )

  def test_explicit_model_path_wins_over_environment(self):
    fake = self._install_onnxruntime()
    os.environ["LIVEAV_BENCH_SILERO_ONNX"] = self._model_path(b"from env")

    vad.SileroModelVad(model_path=self._model_path(b"explicit")).preflight()
    vad.SileroModelVad().preflight()

    self.assertEqual(
        [session.model for session in fake.sessions],
        [b"explicit", b"from env"],
    )

  def test_finds_model_of_installed_silero_vad_without_importing_it(self):
    fake = self._install_onnxruntime()
    site = self.create_tempdir()
    site.create_file(
        "silero_vad/__init__.py", content="raise ImportError('imported')"
    )
    site.create_file(
        "silero_vad/data/silero_vad.onnx", content=b"installed", mode="wb"
    )
    self.enter_context(
        mock.patch.object(
            vad, "_bundled_model_path", autospec=True, return_value=None
        )
    )
    self.enter_context(
        mock.patch.object(sys, "path", [site.full_path, *sys.path])
    )

    vad.SileroModelVad().preflight()

    self.assertEqual(fake.sessions[0].model, b"installed")
    self.assertNotIn("silero_vad", sys.modules)

  def test_bundled_model_beats_installed_while_explicit_and_env_beat_bundled(
      self,
  ):
    fake = self._install_onnxruntime()
    bundled_path = self._model_path(b"bundled")
    site = self.create_tempdir()
    site.create_file(
        "silero_vad/__init__.py", content="raise ImportError('imported')"
    )
    site.create_file(
        "silero_vad/data/silero_vad.onnx", content=b"installed", mode="wb"
    )
    self.enter_context(
        mock.patch.object(
            vad, "_bundled_model_path", autospec=True, return_value=bundled_path
        )
    )
    self.enter_context(
        mock.patch.object(sys, "path", [site.full_path, *sys.path])
    )

    vad.SileroModelVad().preflight()
    vad.SileroModelVad(model_path=self._model_path(b"explicit")).preflight()
    os.environ["LIVEAV_BENCH_SILERO_ONNX"] = self._model_path(b"from env")
    vad.SileroModelVad().preflight()

    self.assertEqual(
        [session.model for session in fake.sessions],
        [b"bundled", b"explicit", b"from env"],
    )
    self.assertNotIn("silero_vad", sys.modules)

  @parameterized.named_parameters(
      ("no_spec", None),
      ("single_file_module", "silero_vad.py"),
      ("package_without_model", "silero_vad/__init__.py"),
  )
  def test_no_model_found_raises(self, installed_file: str | None):
    self._install_onnxruntime()
    self.enter_context(
        mock.patch.object(
            vad, "_bundled_model_path", autospec=True, return_value=None
        )
    )
    if installed_file is None:
      self.enter_context(
          mock.patch.object(
              importlib.util, "find_spec", autospec=True, return_value=None
          )
      )
    else:
      site = self.create_tempdir()
      site.create_file(installed_file, content="raise ImportError('imported')")
      self.enter_context(
          mock.patch.object(sys, "path", [site.full_path, *sys.path])
      )

    with self.assertRaisesRegex(vad.VadConfigError, "No silero_vad.onnx found"):
      vad.SileroModelVad().preflight()
    self.assertNotIn("silero_vad", sys.modules)

  @parameterized.named_parameters(
      ("explicit", {"model_path": "/nonexistent/silero_vad.onnx"}, {}),
      (
          "environment",
          {},
          {"LIVEAV_BENCH_SILERO_ONNX": "/nonexistent/silero_vad.onnx"},
      ),
  )
  def test_missing_model_file_raises(
      self, kwargs: dict[str, Any], environ: dict[str, str]
  ):
    self._install_onnxruntime()
    os.environ.update(environ)

    with self.assertRaisesRegex(vad.VadConfigError, "is not a file"):
      vad.SileroModelVad(**kwargs).preflight()

  @parameterized.named_parameters(*_SUPPORTED_RATES)
  def test_returns_one_flag_per_complete_30ms_frame(self, sample_rate: int):
    self._install_onnxruntime()
    detector = vad.SileroModelVad(model_path=self._model_path())
    frame = _frame_samples(sample_rate)

    for n_samples in (0, frame - 1, frame, frame + 1, 7 * frame + frame // 2):
      with self.subTest(n_samples=n_samples):
        samples = _tone(n_samples, sample_rate)

        voiced = detector(samples, sample_rate)

        self.assertEqual(voiced, [True] * (n_samples // frame))
        self.assertEqual(voiced, timing.voice_frames(samples, sample_rate))

  @parameterized.named_parameters(*_SUPPORTED_RATES)
  def test_frames_stay_aligned_with_audio_at_any_position(
      self, sample_rate: int
  ):
    # The fake model hears speech in exactly the chunks that carry energy, so
    # a frame is voiced only if it maps to the chunks holding its own audio.
    self._install_onnxruntime(_chunk_has_energy)
    detector = vad.SileroModelVad(model_path=self._model_path())
    frame = _frame_samples(sample_rate)
    n_frames = 400
    bursts = (0, 1, 133, 134, 250, 399)
    samples = array.array("h", bytes(2 * n_frames * frame))
    for idx in bursts:
      samples[idx * frame : (idx + 1) * frame] = _tone(frame, sample_rate)

    voiced = detector(samples, sample_rate)

    self.assertEqual(voiced, [idx in bursts for idx in range(n_frames)])

  def test_frames_do_not_drift_over_three_minutes_at_22050hz(self):
    # A 30 ms frame is 661 samples at 22.05 kHz (29.98 ms), so frame `i` is
    # not at `i * 30` ms: by the last frame the two differ by 136 ms.
    self._install_onnxruntime(_chunk_has_energy)
    detector = vad.SileroModelVad(model_path=self._model_path())
    sample_rate = 22050
    frame = _frame_samples(sample_rate)
    n_frames = 181 * sample_rate // frame
    bursts = (0, 3000, n_frames - 1)
    # Ends in a partial frame.
    samples = array.array("h", bytes(2 * (n_frames * frame + 200)))
    for idx in bursts:
      samples[idx * frame : (idx + 1) * frame] = _tone(frame, sample_rate)

    voiced = detector(samples, sample_rate)

    self.assertGreaterEqual(len(samples) / sample_rate, 180.0)
    self.assertLen(voiced, n_frames)
    self.assertEqual(
        [idx for idx, is_voiced in enumerate(voiced) if is_voiced],
        list(bursts),
    )

  def test_floor_gates_frames_the_model_calls_speech(self):
    self._install_onnxruntime(_always(1.0))
    # 10 frames each at -30.3 dBFS, -50.3 dBFS (hiss), silence, -30.3 dBFS.
    samples = array.array(
        "h",
        _square(7200, 1000)
        + _square(7200, 100)
        + [0] * 7200
        + _square(7200, 1000),
    )
    expected = [True] * 10 + [False] * 20 + [True] * 10

    default_floor = vad.SileroModelVad(model_path=self._model_path())
    low_floor = vad.SileroModelVad(
        floor_dbfs=-60.0, model_path=self._model_path()
    )

    self.assertEqual(default_floor(samples, 24000), expected)
    self.assertEqual(
        low_floor(samples, 24000),
        [True] * 20 + [False] * 10 + [True] * 10,
    )

  def test_audio_below_floor_never_runs_the_model(self):
    fake = self._install_onnxruntime(_always(1.0))
    detector = vad.SileroModelVad(model_path=self._model_path())

    voiced = detector(array.array("h", _square(7200, 100)), 24000)

    self.assertEqual(voiced, [False] * 10)
    self.assertEmpty(fake.sessions[0].windows)

  @parameterized.named_parameters(
      ("at_threshold", 0.5, 0.5, True),
      ("below_threshold", 0.49, 0.5, False),
      ("above_low_threshold", 0.2, 0.1, True),
      ("below_full_threshold", 0.99, 1.0, False),
      ("at_full_threshold", 1.0, 1.0, True),
  )
  def test_threshold_is_inclusive(
      self, probability: float, threshold: float, expected: bool
  ):
    self._install_onnxruntime(_always(probability))
    detector = vad.SileroModelVad(
        threshold=threshold, model_path=self._model_path()
    )

    voiced = detector(_tone(4800, 16000), 16000)

    self.assertEqual(voiced, [expected] * 10)

  def test_frame_is_voiced_when_any_overlapping_chunk_is_speech(self):
    # Only chunk 1 (samples 512-1023 at 16 kHz) is speech; 30 ms frames 1
    # (480-959) and 2 (960-1439) overlap it.
    self._install_onnxruntime(lambda index, chunk: float(index == 1))
    detector = vad.SileroModelVad(model_path=self._model_path())

    voiced = detector(_tone(480 * 5, 16000), 16000)

    self.assertEqual(voiced, [False, True, True, False, False])

  def test_each_call_starts_from_fresh_state_and_context(self):
    # Speech in the first chunk of a call only: a call that inherited the
    # state of an earlier one would have no first chunk.
    fake = self._install_onnxruntime(lambda index, chunk: float(index == 0))
    detector = vad.SileroModelVad(model_path=self._model_path())
    samples = _tone(1536, 16000)

    first = detector(samples, 16000)
    second = detector(samples, 16000)

    self.assertEqual(first, [True, True, False])
    self.assertEqual(second, first)
    windows = fake.sessions[0].windows
    self.assertLen(windows, 6)
    for call_start in (0, 3):
      np.testing.assert_array_equal(windows[call_start][0, :_CONTEXT], 0.0)
      for prev, cur in zip(
          windows[call_start : call_start + 2],
          windows[call_start + 1 : call_start + 3],
      ):
        np.testing.assert_array_equal(cur[0, :_CONTEXT], prev[0, -_CONTEXT:])

  def test_concurrent_calls_do_not_share_state(self):
    self._install_onnxruntime(lambda index, chunk: float(index % 3 == 0))
    detector = vad.SileroModelVad(model_path=self._model_path())
    clips = [_tone(16000 + 480 * i, 16000) for i in range(8)]
    expected = [detector(clip, 16000) for clip in clips]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
      voiced = list(pool.map(lambda clip: detector(clip, 16000), clips * 4))

    self.assertEqual(voiced, expected * 4)
    self.assertIn(True, expected[0])
    self.assertIn(False, expected[0])

  def test_16khz_audio_reaches_model_unresampled_and_zero_padded(self):
    samples = array.array("h", [-32768, 32767, 1, -1, 0, 12345] * 100)

    model_input = self._model_input(samples, 16000)

    self.assertEqual(model_input.dtype, np.float32)
    self.assertLen(model_input, 2 * _CHUNK)
    np.testing.assert_array_equal(
        model_input[:600], np.array(samples, dtype=np.float64) / 32768.0
    )
    np.testing.assert_array_equal(model_input[600:], 0.0)

  @parameterized.named_parameters(
      ("upsample_8khz", 8000),
      ("rate_22050hz", 22050),
      ("rate_24khz", 24000),
      ("rate_44100hz", 44100),
      ("rate_48khz", 48000),
  )
  def test_resampled_audio_matches_reference_windowed_sinc(
      self, sample_rate: int
  ):
    samples = array.array(
        "h",
        (
            round(9000 * math.sin(0.37 * i) + 7000 * math.sin(0.011 * i * i))
            for i in range(sample_rate // 20)
        ),
    )
    expected = _reference_resample(samples, sample_rate)

    model_input = self._model_input(samples, sample_rate)

    self.assertLen(expected, 800)
    np.testing.assert_allclose(model_input[:800], expected, atol=1e-6)
    np.testing.assert_array_equal(model_input[800:], 0.0)

  @parameterized.named_parameters(
      # (rate, tone Hz, expected amplitude relative to the input tone)
      ("passband_48khz", 48000, 1000.0, 1.0),
      ("passband_24khz", 24000, 3000.0, 1.0),
      ("passband_22050hz", 22050, 3000.0, 1.0),
      ("passband_upsampled_8khz", 8000, 1000.0, 1.0),
      # 10 kHz and 11 kHz would alias to 6 kHz and 5 kHz at 16 kHz.
      ("stopband_48khz", 48000, 10000.0, 0.0),
      ("stopband_24khz", 24000, 11000.0, 0.0),
      ("stopband_22050hz", 22050, 10000.0, 0.0),
  )
  def test_resampler_keeps_passband_and_rejects_aliases(
      self, sample_rate: int, hz: float, expected_gain: float
  ):
    amplitude = 16384
    samples = _tone(sample_rate // 5, sample_rate, hz=hz, amplitude=amplitude)

    model_input = self._model_input(samples, sample_rate)

    # Away from the edges, where the filter sees zeros outside the audio.
    interior = np.arange(400, 2800)
    expected = (
        expected_gain
        * (amplitude / 32768.0)
        * np.sin(2.0 * np.pi * hz * interior / _SILERO_RATE)
    )
    np.testing.assert_allclose(model_input[interior], expected, atol=1e-3)

  def test_resampler_has_unit_gain_at_dc(self):
    samples = array.array("h", [8192] * 4410)

    model_input = self._model_input(samples, 22050)

    np.testing.assert_allclose(model_input[400:2800], 0.25, atol=1e-6)


class SileroModelVadRealModelTest(parameterized.TestCase):
  """`SileroModelVad` on the real Silero weights."""

  def setUp(self):
    super().setUp()
    self.detector = self._loaded(vad.SileroModelVad())

  def _loaded(self, detector: vad.SileroModelVad) -> vad.SileroModelVad:
    try:
      detector.preflight()
    except vad.VadConfigError as e:
      if _REQUIRE_REAL_MODEL:
        raise
      self.skipTest(f"The Silero model is unavailable: {e!r}")
    return detector

  def _speech(self) -> array.array[int]:
    """Returns 16 kHz speech (with pauses) recorded well above the floor."""
    path = _speech_wav_path()
    if not path:
      self.assertFalse(_REQUIRE_REAL_MODEL, "The speech recording is missing.")
      self.skipTest(f"Set {_SPEECH_WAV_ENV} to a 16 kHz WAV of speech.")
    self.assertEqual(audio_io.read_wav_info(path).sample_rate, _SILERO_RATE)
    return audio_io.read_pcm16(path)

  def test_default_model_is_the_official_release(self):
    self.assertEqual(
        self.detector.describe(),
        {
            "backend": "silero",
            "floor_dbfs": -45.0,
            "threshold": 0.5,
            "model_version": vad.OFFICIAL_SILERO_MODEL_VERSION,
        },
    )

  @parameterized.named_parameters(*_SUPPORTED_RATES)
  def test_silence_is_not_speech(self, sample_rate: int):
    silence = array.array("h", bytes(2 * 2 * sample_rate))
    # A floor below digital silence leaves the decision to the model alone.
    model_only = self._loaded(vad.SileroModelVad(floor_dbfs=-300.0))
    n_frames = 2 * sample_rate // _frame_samples(sample_rate)

    self.assertEqual(self.detector(silence, sample_rate), [False] * n_frames)
    self.assertEqual(model_only(silence, sample_rate), [False] * n_frames)

  def test_speech_is_detected_between_pauses(self):
    speech = self._speech()

    voiced = self.detector(speech, _SILERO_RATE)

    self.assertLen(voiced, len(speech) // 480)
    energy = vad.EnergyModelVad()(speech, _SILERO_RATE)
    voiced_fraction = sum(voiced) / len(voiced)
    self.assertBetween(voiced_fraction, 0.3, 0.95)
    # The floor gate: Silero never adds frames the energy floor rejects.
    self.assertFalse(
        any(v and not e for v, e in zip(voiced, energy, strict=True))
    )
    self.assertNotIn("torch", sys.modules)
    self.assertNotIn("silero_vad", sys.modules)

  @parameterized.named_parameters(
      ("rate_24khz", 24000),
      ("rate_48khz", 48000),
      ("rate_22050hz", 22050),
  )
  def test_speech_is_detected_alike_after_resampling(self, sample_rate: int):
    speech = np.asarray(self._speech()[: 20 * _SILERO_RATE], dtype=np.float64)
    seconds = np.arange(20 * sample_rate) / sample_rate
    resampled = array.array(
        "h",
        np.interp(seconds * _SILERO_RATE, np.arange(len(speech)), speech)
        .round()
        .astype(np.int16)
        .tobytes(),
    )

    voiced = self.detector(resampled, sample_rate)
    voiced_16k = self.detector(
        array.array("h", speech.astype(np.int16).tobytes()), _SILERO_RATE
    )

    # Frames are 30 ms at both rates here (29.98 ms at 22.05 kHz).
    n_frames = min(len(voiced), len(voiced_16k))
    agreement = sum(
        a == b for a, b in zip(voiced[:n_frames], voiced_16k[:n_frames])
    )
    self.assertGreaterEqual(n_frames, 666)
    self.assertGreaterEqual(agreement / n_frames, 0.95)
    self.assertIn(True, voiced)

  def test_speech_attenuated_below_floor_is_not_detected(self):
    speech = self._speech()
    # Peak 150 is -46.8 dBFS, so every frame's RMS is below the -45 dBFS floor.
    gain = 150.0 / max(abs(sample) for sample in speech)
    quiet = array.array("h", (round(gain * sample) for sample in speech))
    model_only = self._loaded(vad.SileroModelVad(floor_dbfs=-300.0))

    self.assertEqual(
        self.detector(quiet, _SILERO_RATE), [False] * (len(quiet) // 480)
    )
    # The model alone still hears the quiet speech: the floor is what gates.
    self.assertIn(True, model_only(quiet, _SILERO_RATE))


if __name__ == "__main__":
  absltest.main()
