import numpy as np
import pytest

import numpy as np

def wind_direction(u, v):
    """Meteorological wind direction in degrees [0, 360).

    This is the direction the wind blows FROM, clockwise from north, with u
    positive eastward and v positive northward. Calm wind (u = v = 0) gives NaN.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    direction = np.degrees(np.arctan2(-u, -v)) % 360.0
    result = np.where((u == 0) & (v == 0), np.nan, direction)
    return float(result) if result.ndim == 0 else result


@pytest.mark.parametrize('u, v, expected', [
    (0, -5, 0.0),
    (-5, 0, 90.0),
    (0, 5, 180.0),
    (5, 0, 270.0),
    (5, 5, 225.0),
    (-5, -5, 45.0),
])
def test_wind_direction_known_directions(u, v, expected):
    assert wind_direction(u, v) == pytest.approx(expected)


def test_wind_direction_array():
    result = wind_direction([-1.0, 1.0], [0.0, 0.0])
    np.testing.assert_allclose(result, [90.0, 270.0])


def test_wind_direction_calm_is_nan():
    assert np.isnan(wind_direction(0, 0))


import numpy as np

def cohens_d(a, b):
    """Cohen's d for two independent groups: (mean(a) - mean(b)) / pooled SD.

    The pooled SD uses sample variances (ddof=1) weighted by degrees of freedom.
    No small-sample (Hedges) correction is applied.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 2 or b.size < 2:
        raise ValueError('each group needs at least two values')
    pooled_var = ((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2)
    if pooled_var == 0:
        raise ValueError('pooled standard deviation is zero')
    return float((a.mean() - b.mean()) / np.sqrt(pooled_var))


def test_cohens_d_equal_sizes():
    assert cohens_d([2, 4, 6], [1, 3, 5]) == pytest.approx(0.5)


def test_cohens_d_sign_flips_with_order():
    assert cohens_d([1, 3, 5], [2, 4, 6]) == pytest.approx(-0.5)


def test_cohens_d_unequal_sizes_uses_weighted_pooling():
    # variances 2.5 (n=5) and 2.0 (n=2): pooled variance = (10 + 2) / 5 = 2.4
    assert cohens_d([1, 2, 3, 4, 5], [1, 3]) == pytest.approx(1 / np.sqrt(2.4))


def test_cohens_d_zero_variance_raises():
    with pytest.raises(ValueError):
        cohens_d([1, 1], [2, 2])


import numpy as np

def shannon_diversity(counts):
    """Shannon diversity H' = -sum(p * ln(p)), using the natural log (nats).

    Species with zero counts are ignored.
    """
    counts = np.asarray(counts, dtype=float)
    if np.any(counts < 0):
        raise ValueError('counts must be non-negative')
    total = counts.sum()
    if total == 0:
        raise ValueError('total count must be positive')
    p = counts[counts > 0] / total
    return float(np.sum(p * np.log(1.0 / p)))


def test_shannon_diversity_even_community():
    assert shannon_diversity([10, 10, 10, 10]) == pytest.approx(np.log(4))


def test_shannon_diversity_uneven_community():
    assert shannon_diversity([1, 3]) == pytest.approx(0.5623351446)


def test_shannon_diversity_single_species_is_zero():
    assert shannon_diversity([7]) == pytest.approx(0.0)


def test_shannon_diversity_ignores_zero_counts():
    assert shannon_diversity([5, 0, 5]) == pytest.approx(np.log(2))


def test_shannon_diversity_empty_community_raises():
    with pytest.raises(ValueError):
        shannon_diversity([0, 0])


import numpy as np

def simpson_diversity(counts):
    """Simpson diversity in the Gini-Simpson form, 1 - sum(p**2).

    Ranges from 0 (one species) towards 1 (high diversity). This is not the
    dominance index sum(p**2), the inverse form 1/sum(p**2), or the unbiased
    form based on n(n-1)/(N(N-1)).
    """
    counts = np.asarray(counts, dtype=float)
    if np.any(counts < 0):
        raise ValueError('counts must be non-negative')
    total = counts.sum()
    if total == 0:
        raise ValueError('total count must be positive')
    p = counts / total
    return float(1.0 - np.sum(p ** 2))


def test_simpson_diversity_even_community():
    assert simpson_diversity([10, 10, 10, 10]) == pytest.approx(0.75)


def test_simpson_diversity_uneven_community():
    # 1 - (0.25**2 + 0.75**2)
    assert simpson_diversity([1, 3]) == pytest.approx(0.375)


def test_simpson_diversity_single_species_is_zero():
    assert simpson_diversity([12]) == pytest.approx(0.0)


def test_simpson_diversity_empty_community_raises():
    with pytest.raises(ValueError):
        simpson_diversity([0, 0])


import numpy as np

def quartiles(x):
    """First and third quartiles as (q1, q3).

    Uses linear interpolation between order statistics (NumPy's default,
    Hyndman-Fan type 7). Other quartile conventions can differ on small samples.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        raise ValueError('x must not be empty')
    q1, q3 = np.percentile(x, [25, 75])
    return float(q1), float(q3)


def test_quartiles_odd_sample():
    assert quartiles([1, 2, 3, 4, 5]) == pytest.approx((2.0, 4.0))


def test_quartiles_interpolates_even_sample():
    assert quartiles([1, 2, 3, 4]) == pytest.approx((1.75, 3.25))


def test_quartiles_order_does_not_matter():
    assert quartiles([5, 1, 4, 2, 3]) == pytest.approx((2.0, 4.0))


def test_quartiles_empty_raises():
    with pytest.raises(ValueError):
        quartiles([])


import numpy as np

def growing_degree_days(tmax, tmin, base):
    """Growing degree days (deg C day) summed over all days.

    Simple averaging method: each day contributes max(0, (tmax + tmin)/2 - base).
    The daily mean is floored at the base; tmin and tmax are not individually
    clipped, and no upper temperature cutoff is applied.
    """
    tmax = np.asarray(tmax, dtype=float)
    tmin = np.asarray(tmin, dtype=float)
    if tmax.shape != tmin.shape:
        raise ValueError('tmax and tmin must have the same length')
    daily = np.maximum((tmax + tmin) / 2.0 - base, 0.0)
    return float(daily.sum())


def test_growing_degree_days_sum():
    assert growing_degree_days([20, 25], [10, 15], 10) == pytest.approx(15.0)


def test_growing_degree_days_cold_day_adds_zero():
    # daily means 15, 20, 6 with base 10 give 5 + 10 + 0
    assert growing_degree_days([20, 25, 10], [10, 15, 2], 10) == pytest.approx(15.0)


def test_growing_degree_days_tmin_below_base_is_not_clipped():
    # mean is 12, so the day contributes 2
    assert growing_degree_days([20], [4], 10) == pytest.approx(2.0)


def test_growing_degree_days_length_mismatch_raises():
    with pytest.raises(ValueError):
        growing_degree_days([20, 25], [10], 10)


import numpy as np

def skewness(x):
    """Adjusted Fisher-Pearson sample skewness, G1.

    G1 = sqrt(n(n-1))/(n-2) * m3 / m2**1.5, where m2 and m3 are central moments
    with divisor n. Matches scipy.stats.skew(x, bias=False), pandas and Excel
    SKEW; it differs from scipy's default, which omits the adjustment.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 3:
        raise ValueError('at least three values are required')
    d = x - x.mean()
    m2 = np.mean(d ** 2)
    if m2 == 0:
        raise ValueError('skewness is undefined for constant data')
    g1 = np.mean(d ** 3) / m2 ** 1.5
    return float(np.sqrt(n * (n - 1)) / (n - 2) * g1)


def test_skewness_symmetric_is_zero():
    assert skewness([1, 2, 3, 4, 5]) == pytest.approx(0.0, abs=1e-12)


def test_skewness_known_value():
    # deviations -2, -1, 3: m2 = 14/3, m3 = 6, adjustment = sqrt(6)
    expected = np.sqrt(6) * 6 / (14 / 3) ** 1.5
    assert skewness([1, 2, 6]) == pytest.approx(expected)


def test_skewness_sign_flips_when_mirrored():
    assert skewness([-1, -2, -6]) == pytest.approx(-skewness([1, 2, 6]))


def test_skewness_constant_raises():
    with pytest.raises(ValueError):
        skewness([2, 2, 2])


import numpy as np

def nrmse(observed, simulated):
    """RMSE divided by the range (max - min) of the observations.

    Returned as a fraction, not a percentage. Other conventions normalise by
    the mean or standard deviation of the observations and give other values.
    """
    observed = np.asarray(observed, dtype=float)
    simulated = np.asarray(simulated, dtype=float)
    if observed.shape != simulated.shape:
        raise ValueError('observed and simulated must have the same shape')
    if observed.size == 0:
        raise ValueError('inputs must not be empty')
    obs_range = observed.max() - observed.min()
    if obs_range == 0:
        raise ValueError('range of observed values is zero')
    rmse = np.sqrt(np.mean((simulated - observed) ** 2))
    return float(rmse / obs_range)


def test_nrmse_perfect_simulation_is_zero():
    assert nrmse([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)


def test_nrmse_constant_offset():
    # RMSE = 1, observed range = 10
    assert nrmse([0, 5, 10], [1, 6, 11]) == pytest.approx(0.1)


def test_nrmse_normalises_by_observed_not_simulated():
    # RMSE = sqrt(4 / 2), observed range = 4
    assert nrmse([2, 6], [2, 8]) == pytest.approx(np.sqrt(2) / 4)


def test_nrmse_constant_observations_raise():
    with pytest.raises(ValueError):
        nrmse([3, 3], [3, 4])


import numpy as np

def snr_db(signal, noise):
    """Signal-to-noise ratio in dB: 10 * log10(P_signal / P_noise).

    Power is the mean squared magnitude of the samples; the mean (DC offset) is
    not removed. `signal` should be the signal alone, not signal plus noise.
    """
    signal_power = np.mean(np.abs(np.asarray(signal)).astype(float) ** 2)
    noise_power = np.mean(np.abs(np.asarray(noise)).astype(float) ** 2)
    if signal_power == 0 or noise_power == 0:
        raise ValueError('signal and noise must both have non-zero power')
    return float(10.0 * np.log10(signal_power / noise_power))


def test_snr_db_amplitude_ratio_ten_is_20_db():
    assert snr_db([10, -10], [1, -1]) == pytest.approx(20.0)


def test_snr_db_equal_power_is_zero():
    assert snr_db([1, -1, 1], [-1, 1]) == pytest.approx(0.0)


def test_snr_db_amplitude_ratio_two():
    assert snr_db([2, -2], [1, -1]) == pytest.approx(6.0205999133)


def test_snr_db_weak_signal_is_negative():
    assert snr_db([1, -1], [10, -10]) == pytest.approx(-20.0)


def test_snr_db_zero_noise_raises():
    with pytest.raises(ValueError):
        snr_db([1, -1], [0, 0])


import numpy as np

def rcf(rpm, radius):
    """Relative centrifugal force (multiples of g).

    rpm is rotor speed in revolutions per minute and radius is in CENTIMETRES.
    Uses the standard formula RCF = 1.118e-5 * radius_cm * rpm**2.
    """
    rpm = np.asarray(rpm, dtype=float)
    radius = np.asarray(radius, dtype=float)
    result = 1.118e-5 * radius * rpm ** 2
    return float(result) if result.ndim == 0 else result


def test_rcf_known_value():
    assert rcf(10000, 10) == pytest.approx(11180.0)


def test_rcf_matches_first_principles():
    # omega**2 * r / g with r = 8 cm = 0.08 m
    omega = 2 * np.pi * 3000 / 60
    assert rcf(3000, 8) == pytest.approx(omega ** 2 * 0.08 / 9.80665, rel=1e-3)


def test_rcf_scales_with_speed_squared():
    assert rcf(2000, 10) == pytest.approx(4 * rcf(1000, 10))


def test_rcf_zero_speed():
    assert rcf(0, 10) == pytest.approx(0.0)


import numpy as np

def autocorrelation(x, lag):
    """Sample autocorrelation at a non-negative integer lag.

    r_k = sum((x[t] - m) * (x[t+k] - m)) / sum((x[t] - m)**2), where m is the
    mean of the whole series. This is the standard ACF estimator, which is not
    rescaled by n/(n-k) and is not the Pearson correlation of the two segments.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if lag < 0 or lag >= n:
        raise ValueError('lag must satisfy 0 <= lag < len(x)')
    d = x - x.mean()
    denom = np.sum(d ** 2)
    if denom == 0:
        raise ValueError('autocorrelation is undefined for constant data')
    return float(np.sum(d[:n - lag] * d[lag:]) / denom)


def test_autocorrelation_lag_zero_is_one():
    assert autocorrelation([1, 3, 2, 5], 0) == pytest.approx(1.0)


def test_autocorrelation_known_values():
    x = [1, 2, 3, 4, 5]
    assert autocorrelation(x, 1) == pytest.approx(0.4)
    assert autocorrelation(x, 2) == pytest.approx(-0.1)


def test_autocorrelation_alternating_series():
    # three products of -1 divided by a sum of squares of 4
    assert autocorrelation([1, -1, 1, -1], 1) == pytest.approx(-0.75)


@pytest.mark.parametrize('lag', [-1, 3])
def test_autocorrelation_invalid_lag_raises(lag):
    with pytest.raises(ValueError):
        autocorrelation([1, 2, 3], lag)


import numpy as np

def coefficient_of_variation(x):
    """Coefficient of variation: sample SD (ddof=1) divided by the mean.

    Returned as a fraction, not a percentage. Only meaningful for ratio-scale
    data; the sign follows the sign of the mean.
    """
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        raise ValueError('at least two values are required')
    mean = x.mean()
    if mean == 0:
        raise ValueError('coefficient of variation is undefined for zero mean')
    return float(x.std(ddof=1) / mean)


def test_coefficient_of_variation_known_value():
    # sample SD = 2, mean = 4
    assert coefficient_of_variation([2, 4, 6]) == pytest.approx(0.5)


def test_coefficient_of_variation_is_scale_invariant():
    assert coefficient_of_variation([20, 40, 60]) == pytest.approx(0.5)


def test_coefficient_of_variation_constant_is_zero():
    assert coefficient_of_variation([5, 5, 5]) == pytest.approx(0.0)


def test_coefficient_of_variation_zero_mean_raises():
    with pytest.raises(ValueError):
        coefficient_of_variation([-1, 1])

