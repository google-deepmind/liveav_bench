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

"""Deterministic bootstrap intervals: BCa for the mean and a cluster percentile.

Implemented using only the Python standard library (`math`, `random`,
`statistics`) with a local `random.Random(seed)` instance so global RNG state is
never mutated.
"""

from __future__ import annotations

from collections.abc import Sequence
import itertools
import math
import random
import statistics


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
  """Returns the linearly interpolated `q`-quantile of non-empty `sorted_vals`.

  Args:
    sorted_vals: Ascending sequence of finite floats.
    q: Quantile probability in `[0.0, 1.0]` (clamped if slightly outside).

  Returns:
    Interpolated quantile value at position `q * (len(sorted_vals) - 1)`.
  """
  clamped = min(1.0, max(0.0, q))
  pos = clamped * (len(sorted_vals) - 1)
  lo = math.floor(pos)
  hi = math.ceil(pos)
  frac = pos - lo
  return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 9999,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
  """Computes a deterministic BCa bootstrap confidence interval for the mean.

  Uses mid-p bias correction, leave-one-out jackknife acceleration, and a local
  `random.Random(seed)` generator. Falls back to the reverse-percentile interval
  when all bootstrap replicates lie strictly on one side of the sample mean
  (`prop_less` is `0.0` or `1.0`) or when the BCa denominator `1 - a * (z0 + z)`
  is non-positive.

  Args:
    values: Sample observations to average.
    n_resamples: Number of bootstrap resamples (`>= 1`).
    confidence_level: Two-sided confidence level strictly between `0` and `1`.
    seed: Seed for the local `random.Random` generator.

  Returns:
    `(low, high)` confidence bounds for the sample mean, `(nan, nan)` when
    `values` is empty or contains non-finite floats, or `(v, v)` when
    `len(values) == 1` or all observations are identical.

  Raises:
    ValueError: If `n_resamples < 1`, `confidence_level` is not in `(0, 1)`, or
      either is a `bool`.
  """
  if isinstance(n_resamples, bool) or n_resamples < 1:
    raise ValueError(f"n_resamples must be >= 1, got {n_resamples!r}")
  if isinstance(confidence_level, bool) or not 0.0 < confidence_level < 1.0:
    raise ValueError(
        f"confidence_level must be in (0, 1), got {confidence_level!r}"
    )

  xs = [float(v) for v in values]
  n = len(xs)
  if n == 0 or any(not math.isfinite(x) for x in xs):
    return (math.nan, math.nan)
  if n == 1 or all(x == xs[0] for x in xs):
    return (xs[0], xs[0])

  theta_hat = sum(xs) / n
  diffs = [x - theta_hat for x in xs]
  sum_sq = sum(d * d for d in diffs)
  denom = 6.0 * (sum_sq**1.5)
  if denom == 0.0:
    return (xs[0], xs[0])
  accel = sum(d * d * d for d in diffs) / denom

  rng = random.Random(seed)
  boot = sorted(sum(rng.choices(xs, k=n)) / n for _ in range(n_resamples))

  alpha = (1.0 - confidence_level) / 2.0
  q_lo_raw = _quantile(boot, alpha)
  q_hi_raw = _quantile(boot, 1.0 - alpha)
  reverse_ci = (2.0 * theta_hat - q_hi_raw, 2.0 * theta_hat - q_lo_raw)

  prop_less = (
      sum(1 for b in boot if b < theta_hat)
      + sum(1 for b in boot if b <= theta_hat)
  ) / (2.0 * len(boot))
  if prop_less in (0.0, 1.0):
    return reverse_ci

  norm = statistics.NormalDist()
  z0 = norm.inv_cdf(prop_less)
  z_lo = norm.inv_cdf(alpha)
  z_hi = norm.inv_cdf(1.0 - alpha)
  denom_lo = 1.0 - accel * (z0 + z_lo)
  denom_hi = 1.0 - accel * (z0 + z_hi)
  if denom_lo <= 0.0 or denom_hi <= 0.0:
    return reverse_ci

  q_lo = norm.cdf(z0 + (z0 + z_lo) / denom_lo)
  q_hi = norm.cdf(z0 + (z0 + z_hi) / denom_hi)
  return (_quantile(boot, q_lo), _quantile(boot, q_hi))


def cluster_bootstrap_mean_ci(
    clusters: Sequence[Sequence[float]],
    *,
    n_resamples: int = 9999,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
  """Computes a deterministic percentile bootstrap CI that resamples clusters.

  Each replicate draws `len(clusters)` clusters with replacement and averages
  every observation in the drawn clusters, so correlated observations (for
  example, tapes cut from one recording) move together. With one observation
  per cluster this is the plain percentile bootstrap of the mean.

  Args:
    clusters: Observations grouped by cluster; empty clusters are ignored.
    n_resamples: Number of bootstrap resamples (`>= 1`).
    confidence_level: Two-sided confidence level strictly between `0` and `1`.
    seed: Seed for the local `random.Random` generator.

  Returns:
    `(low, high)` confidence bounds for the pooled mean, or `(nan, nan)` when
    there are no observations or any is non-finite.

  Raises:
    ValueError: If `n_resamples < 1`, `confidence_level` is not in `(0, 1)`, or
      either is a `bool`.
  """
  if isinstance(n_resamples, bool) or n_resamples < 1:
    raise ValueError(f"n_resamples must be >= 1, got {n_resamples!r}")
  if isinstance(confidence_level, bool) or not 0.0 < confidence_level < 1.0:
    raise ValueError(
        f"confidence_level must be in (0, 1), got {confidence_level!r}"
    )
  groups = [[float(v) for v in c] for c in clusters if c]
  xs = list(itertools.chain.from_iterable(groups))
  if not xs or any(not math.isfinite(x) for x in xs):
    return (math.nan, math.nan)
  sums = [(sum(g), len(g)) for g in groups]
  rng = random.Random(seed)
  boot = []
  for _ in range(n_resamples):
    draw = rng.choices(sums, k=len(sums))
    boot.append(sum(s for s, _ in draw) / sum(n for _, n in draw))
  boot.sort()
  alpha = (1.0 - confidence_level) / 2.0
  return (_quantile(boot, alpha), _quantile(boot, 1.0 - alpha))


def percentile_interval(
    samples: Sequence[float], *, confidence_level: float = 0.95
) -> tuple[float, float]:
  """Returns the two-sided percentile interval of bootstrap `samples`.

  Args:
    samples: Bootstrap replicate values; non-finite values are ignored.
    confidence_level: Two-sided confidence level strictly between `0` and `1`.

  Returns:
    `(low, high)`, or `(nan, nan)` when no sample is finite.

  Raises:
    ValueError: If `confidence_level` is not in `(0, 1)` or is a `bool`.
  """
  if isinstance(confidence_level, bool) or not 0.0 < confidence_level < 1.0:
    raise ValueError(
        f"confidence_level must be in (0, 1), got {confidence_level!r}"
    )
  vals = sorted(float(x) for x in samples if math.isfinite(x))
  if not vals:
    return (math.nan, math.nan)
  alpha = (1.0 - confidence_level) / 2.0
  return (_quantile(vals, alpha), _quantile(vals, 1.0 - alpha))
