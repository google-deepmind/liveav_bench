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

"""Tests for bootstrap confidence intervals."""

from __future__ import annotations

import math
import random

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench.metrics import ci


class BootstrapMeanCiTest(parameterized.TestCase):

  def test_empty_values_returns_nan_pair(self):
    low, high = ci.bootstrap_mean_ci([])

    self.assertTrue(math.isnan(low))
    self.assertTrue(math.isnan(high))

  @parameterized.named_parameters(
      ("nan", math.nan),
      ("pos_inf", math.inf),
      ("neg_inf", -math.inf),
  )
  def test_non_finite_element_returns_nan_pair(self, bad_value: float):
    low, high = ci.bootstrap_mean_ci([1.0, bad_value, 2.0])

    self.assertTrue(math.isnan(low))
    self.assertTrue(math.isnan(high))

  @parameterized.named_parameters(
      ("zero", 0.0),
      ("positive", 0.75),
      ("negative", -12.5),
  )
  def test_single_value_returns_degenerate_interval(self, value: float):
    low, high = ci.bootstrap_mean_ci([value])

    self.assertEqual((low, high), (value, value))

  @parameterized.named_parameters(
      ("five_0p4", 0.4, 5),
      ("three_0p1", 0.1, 3),
      ("twelve_0p1", 0.1, 12),
      ("twelve_0p2", 0.2, 12),
      ("fourteen_0p3", 0.3, 14),
      ("twenty_four_0p7", 0.7, 24),
  )
  def test_identical_values_returns_exact_constant_mean(
      self, value: float, count: int
  ):
    low, high = ci.bootstrap_mean_ci([value] * count)

    self.assertEqual((low, high), (value, value))

  def test_same_seed_produces_identical_bounds(self):
    samples = [0.2, 0.5, 0.7, 0.9, 1.0, 0.4, 0.8]

    first = ci.bootstrap_mean_ci(samples, n_resamples=2000, seed=42)
    second = ci.bootstrap_mean_ci(samples, n_resamples=2000, seed=42)

    self.assertEqual(first, second)

  def test_does_not_mutate_global_random_state(self):
    samples = [0.2, 0.5, 0.7, 0.9, 1.0, 0.4, 0.8]
    random.seed(12345)
    state_before = random.getstate()

    ci.bootstrap_mean_ci(samples, n_resamples=2000, seed=42)

    self.assertEqual(random.getstate(), state_before)

  def test_symmetric_sample_brackets_mean(self):
    samples = [float(i) for i in range(1, 11)]
    mean = sum(samples) / len(samples)

    low, high = ci.bootstrap_mean_ci(samples)

    self.assertLess(low, mean)
    self.assertGreater(high, mean)
    self.assertAlmostEqual(low, 3.7, delta=0.4)
    self.assertAlmostEqual(high, 7.3, delta=0.4)

  def test_right_skewed_sample_shifts_upper_tail_further(self):
    samples = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 5.0, 20.0]
    mean = sum(samples) / len(samples)

    low, high = ci.bootstrap_mean_ci(samples)

    self.assertLess(low, mean)
    self.assertGreater(high, mean)
    self.assertGreater(high - mean, mean - low)

  def test_binary_bernoulli_bounds_stay_within_unit_interval(self):
    samples = [1.0] * 8 + [0.0] * 2

    low, high = ci.bootstrap_mean_ci(samples)

    self.assertGreaterEqual(low, 0.0)
    self.assertLess(low, 0.8)
    self.assertGreater(high, 0.8)
    self.assertLessEqual(high, 1.0)

  @parameterized.named_parameters(
      ("pair", [0.0, 1.0], (0.0, 1.0)),
      ("balanced_ten", [0.0] * 5 + [1.0] * 5, (0.2, 0.8)),
  )
  def test_binary_symmetric_samples_handle_ties_symmetrically(
      self, samples: list[float], expected: tuple[float, float]
  ):
    low, high = ci.bootstrap_mean_ci(samples, n_resamples=9999, seed=0)

    self.assertAlmostEqual(low, expected[0], places=12)
    self.assertAlmostEqual(high, expected[1], places=12)

  @parameterized.named_parameters(
      ("twenty_percent", [0.0] * 8 + [1.0] * 2),
      ("five_percent", [0.0] * 19 + [1.0]),
  )
  def test_binary_complement_symmetry_preserves_interval_reflection(
      self, samples: list[float]
  ):
    low, high = ci.bootstrap_mean_ci(samples, n_resamples=9999, seed=0)
    comp_low, comp_high = ci.bootstrap_mean_ci(
        [1.0 - x for x in samples], n_resamples=9999, seed=0
    )

    self.assertAlmostEqual(low, 1.0 - comp_high, places=12)
    self.assertAlmostEqual(high, 1.0 - comp_low, places=12)

  @parameterized.named_parameters(
      ("all_above", 0),
      ("all_below", 3),
  )
  def test_degenerate_prop_less_uses_reverse_percentile_fallback(
      self, seed: int
  ):
    samples = [1.0, 2.0, 3.0, 4.0]
    expected_b = sum(random.Random(seed).choices(samples, k=4)) / 4.0
    expected = 2.0 * 2.5 - expected_b

    low, high = ci.bootstrap_mean_ci(samples, n_resamples=1, seed=seed)

    self.assertEqual((low, high), (expected, expected))

  def test_non_positive_bca_denominator_uses_reverse_percentile_fallback(self):
    samples = [1000.0] * 199 + [0.0]
    theta_hat = sum(samples) / len(samples)
    rng = random.Random(0)
    boot = sorted(sum(rng.choices(samples, k=200)) / 200.0 for _ in range(500))
    expected_low = 2.0 * theta_hat - boot[-1]

    low, high = ci.bootstrap_mean_ci(
        samples, n_resamples=500, confidence_level=1.0 - 1e-10, seed=0
    )

    self.assertAlmostEqual(low, expected_low, delta=1e-4)
    self.assertLessEqual(low, high)

  def test_higher_confidence_level_widens_interval(self):
    samples = [1.0, 2.5, 3.0, 4.5, 6.0, 7.5, 9.0]

    low_90, high_90 = ci.bootstrap_mean_ci(samples, confidence_level=0.90)
    low_99, high_99 = ci.bootstrap_mean_ci(samples, confidence_level=0.99)

    self.assertLess(low_99, low_90)
    self.assertGreater(high_99, high_90)

  @parameterized.named_parameters(
      ("zero_resamples", 0, 0.95, "n_resamples"),
      ("negative_resamples", -5, 0.95, "n_resamples"),
      ("bool_true_resamples", True, 0.95, "n_resamples"),
      ("bool_false_resamples", False, 0.95, "n_resamples"),
      ("confidence_zero", 100, 0.0, "confidence_level"),
      ("confidence_one", 100, 1.0, "confidence_level"),
      ("confidence_above_one", 100, 1.05, "confidence_level"),
      ("confidence_negative", 100, -0.5, "confidence_level"),
      ("confidence_nan", 100, math.nan, "confidence_level"),
      ("bool_true_confidence", 100, True, "confidence_level"),
      ("bool_false_confidence", 100, False, "confidence_level"),
  )
  def test_invalid_hyperparameters_raise_value_error(
      self, n_resamples: int, confidence_level: float, expected_regex: str
  ):
    with self.assertRaisesRegex(ValueError, expected_regex):
      ci.bootstrap_mean_ci(
          [1.0, 2.0],
          n_resamples=n_resamples,
          confidence_level=confidence_level,
      )


class ClusterBootstrapMeanCiTest(parameterized.TestCase):

  def test_cluster_bootstrap_empty_clusters_returns_nan_pair(self):
    low, high = ci.cluster_bootstrap_mean_ci([[], []])

    self.assertTrue(math.isnan(low))
    self.assertTrue(math.isnan(high))

  def test_cluster_bootstrap_non_finite_value_returns_nan_pair(self):
    low, high = ci.cluster_bootstrap_mean_ci([[1.0], [math.nan]])

    self.assertTrue(math.isnan(low))
    self.assertTrue(math.isnan(high))

  def test_cluster_bootstrap_identical_values_returns_degenerate_interval(
      self,
  ):
    self.assertEqual(
        ci.cluster_bootstrap_mean_ci([[0.5, 0.5], [0.5]]), (0.5, 0.5)
    )

  def test_cluster_bootstrap_single_cluster_returns_its_pooled_mean(self):
    # Every replicate redraws the only cluster.
    self.assertEqual(
        ci.cluster_bootstrap_mean_ci([[0.0, 1.0, 1.0, 0.0]], n_resamples=99),
        (0.5, 0.5),
    )

  def test_cluster_bootstrap_correlated_clusters_widen_interval(self):
    # The same 8 observations, independent versus two perfectly correlated
    # clusters of 4.
    independent = ci.cluster_bootstrap_mean_ci(
        [[1.0], [1.0], [1.0], [1.0], [0.0], [0.0], [0.0], [0.0]],
        n_resamples=999,
    )
    correlated = ci.cluster_bootstrap_mean_ci(
        [[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]], n_resamples=999
    )

    self.assertLess(correlated[0], independent[0])
    self.assertGreater(correlated[1], independent[1])
    self.assertEqual(correlated, (0.0, 1.0))

  def test_cluster_bootstrap_same_seed_is_deterministic(self):
    clusters = [[0.1, 0.4], [0.9], [0.3, 0.2, 0.8]]

    self.assertEqual(
        ci.cluster_bootstrap_mean_ci(clusters, n_resamples=199, seed=3),
        ci.cluster_bootstrap_mean_ci(clusters, n_resamples=199, seed=3),
    )

  @parameterized.named_parameters(
      ("zero_resamples", 0, 0.95, "n_resamples"),
      ("bool_resamples", True, 0.95, "n_resamples"),
      ("confidence_one", 100, 1.0, "confidence_level"),
      ("confidence_zero", 100, 0.0, "confidence_level"),
  )
  def test_cluster_bootstrap_invalid_hyperparameters_raise_value_error(
      self, n_resamples: int, confidence_level: float, expected_regex: str
  ):
    with self.assertRaisesRegex(ValueError, expected_regex):
      ci.cluster_bootstrap_mean_ci(
          [[1.0], [2.0]],
          n_resamples=n_resamples,
          confidence_level=confidence_level,
      )


class PercentileIntervalTest(absltest.TestCase):

  def test_percentile_interval_interpolates_tails(self):
    samples = [float(i) for i in range(101)]

    low, high = ci.percentile_interval(samples)

    self.assertAlmostEqual(low, 2.5)
    self.assertAlmostEqual(high, 97.5)

  def test_percentile_interval_ignores_non_finite_and_empty_is_nan(self):
    self.assertEqual(ci.percentile_interval([1.0, math.nan, 1.0]), (1.0, 1.0))
    low, high = ci.percentile_interval([math.inf])
    self.assertTrue(math.isnan(low) and math.isnan(high))

  def test_percentile_interval_invalid_confidence_raises(self):
    with self.assertRaisesRegex(ValueError, "confidence_level"):
      ci.percentile_interval([1.0], confidence_level=1.0)


if __name__ == "__main__":
  absltest.main()
