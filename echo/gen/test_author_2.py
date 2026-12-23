import numpy as np
import pytest

import numpy as np

def wind_direction(u, v):
    """Meteorological wind direction in degrees [0, 360).

    This is the direction the wind blows FROM, clockwise from north, with u
    positive eastward and v positive northward. Calm wind (u = v = 0) gives nan.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    direction = (270.0 - np.degrees(np.arctan2(v, u))) % 360.0
    direction = np.where((u == 0) & (v == 0), np.nan, direction)
    return float(direction) if direction.ndim == 0 else direction


@pytest.mark.parametrize('u, v, expected', [
    (0, -1, 0.0),
    (-1, 0, 90.0),
    (0, 1, 180.0),
    (1, 0, 270.0),
    (-1, -1, 45.0),
    (1, 1, 225.0),
])
def test_wind_direction_known_values(u, v, expected):
    assert wind_direction(u, v) == pytest.approx(expected)


def test_wind_direction_array():
    result = wind_direction([-1, 0], [0, 1])
    np.testing.assert_allclose(result, [90.0, 180.0])


def test_wind_direction_calm_is_nan():
    assert np.isnan(wind_direction(0, 0))


import numpy as np

def cohens_d(a, b):
    """Cohen's d for two independent groups: (mean(a) - mean(b)) / pooled SD.

    The pooled SD uses the sample variances (ddof=1) weighted by degrees of freedom.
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


def test_cohens_d_unequal_sizes():
    # variances 2.5 (n=5) and 2 (n=2): pooled variance = 12 / 5 = 2.4
    assert cohens_d([1, 2, 3, 4, 5], [4, 6]) == pytest.approx(-2 / np.sqrt(2.4))


def test_cohens_d_zero_variance_raises():
    with pytest.raises(ValueError):
        cohens_d([1, 1], [2, 2])


import numpy as np

def shannon_diversity(counts):
    """Shannon diversity H' = -sum(p * ln(p)), using the natural log (nats).

    Species with zero count are ignored.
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
    assert shannon_diversity([1, 1, 1, 1]) == pytest.approx(np.log(4))


def test_shannon_diversity_uneven_community():
    expected = -(0.75 * np.log(0.75) + 0.25 * np.log(0.25))
    assert shannon_diversity([3, 1]) == pytest.approx(expected)


def test_shannon_diversity_ignores_zero_counts():
    assert shannon_diversity([10, 0, 10]) == pytest.approx(np.log(2))


def test_shannon_diversity_single_species():
    assert shannon_diversity([7]) == pytest.approx(0.0)


import numpy as np

def simpson_diversity(counts):
    """Simpson diversity in the Gini-Simpson form, 1 - sum(p**2).

    Higher means more diverse. This is neither the dominance index sum(p**2),
    nor the inverse form 1 / sum(p**2), nor the finite-sample n(n-1) version.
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
    assert simpson_diversity([5, 5]) == pytest.approx(0.5)


def test_simpson_diversity_uneven_community():
    # 1 - (1 + 4 + 9 + 16) / 100
    assert simpson_diversity([1, 2, 3, 4]) == pytest.approx(0.7)


def test_simpson_diversity_single_species():
    assert simpson_diversity([9, 0]) == pytest.approx(0.0)


import numpy as np

def quartiles(x):
    """First and third quartile (q1, q3) by linear interpolation.

    Uses numpy's default percentile method (Hyndman-Fan type 7, also the default
    in R and Excel QUARTILE.INC). Other quartile definitions can differ for small samples.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        raise ValueError('x must not be empty')
    q1, q3 = np.percentile(x, [25, 75])
    return float(q1), float(q3)


def test_quartiles_interpolated():
    assert quartiles([1, 2, 3, 4]) == pytest.approx((1.75, 3.25))


def test_quartiles_unsorted_input():
    assert quartiles([5, 1, 4, 2, 3]) == pytest.approx((2.0, 4.0))


import numpy as np

def growing_degree_days(tmax, tmin, base):
    """Growing degree days (deg C day) summed over all days.

    Simple averaging method: each day contributes max(0, (tmax + tmin) / 2 - base).
    The daily mean is floored at the base; tmax and tmin are not clipped
    individually, and no upper temperature threshold is applied.
    """
    tmax = np.asarray(tmax, dtype=float)
    tmin = np.asarray(tmin, dtype=float)
    if tmax.shape != tmin.shape:
        raise ValueError('tmax and tmin must have the same length')
    return float(np.sum(np.maximum((tmax + tmin) / 2.0 - base, 0.0)))


def test_growing_degree_days_sum_with_cold_day():
    # daily contributions: 5, 10 and 0 (mean of 5 is below base)
    assert growing_degree_days([20, 25, 10], [10, 15, 0], 10) == pytest.approx(15.0)


def test_growing_degree_days_tmin_below_base_not_clipped():
    # mean is 13, so 3 degree days
    assert growing_degree_days([20], [6], 10) == pytest.approx(3.0)


def test_growing_degree_days_length_mismatch():
    with pytest.raises(ValueError):
        growing_degree_days([20, 21], [10], 10)


import numpy as np

def skewness(x):
    """Moment coefficient of skewness, g1 = m3 / m2**1.5.

    m2 and m3 are central moments with divisor n, so no small-sample bias
    correction is applied (same as scipy.stats.skew with bias=True). Excel SKEW
    and pandas report the adjusted version, g1 * sqrt(n * (n - 1)) / (n - 2).
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        raise ValueError('x must not be empty')
    d = x - x.mean()
    m2 = np.mean(d ** 2)
    if m2 == 0:
        raise ValueError('skewness is undefined for constant data')
    return float(np.mean(d ** 3) / m2 ** 1.5)


def test_skewness_known_value():
    # deviations -1, -1, 2: m2 = 2, m3 = 2
    assert skewness([0, 0, 3]) == pytest.approx(1 / np.sqrt(2))


def test_skewness_symmetric_is_zero():
    assert skewness([1, 2, 3, 4, 5]) == pytest.approx(0.0, abs=1e-12)


def test_skewness_sign_flips():
    assert skewness([0, 0, -3]) == pytest.approx(-1 / np.sqrt(2))


def test_skewness_constant_raises():
    with pytest.raises(ValueError):
        skewness([2, 2, 2])


import numpy as np

def nrmse(observed, simulated):
    """RMSE divided by the range (max - min) of the observations, as a fraction.

    Other conventions normalise by the mean or standard deviation of the
    observations, so state the choice when reporting.
    """
    observed = np.asarray(observed, dtype=float)
    simulated = np.asarray(simulated, dtype=float)
    if observed.shape != simulated.shape:
        raise ValueError('observed and simulated must have the same shape')
    value_range = observed.max() - observed.min()
    if value_range == 0:
        raise ValueError('range of observed values is zero')
    rmse = np.sqrt(np.mean((simulated - observed) ** 2))
    return float(rmse / value_range)


def test_nrmse_constant_offset():
    # RMSE = 1, observed range = 4
    assert nrmse([1, 2, 3, 5], [2, 3, 4, 6]) == pytest.approx(0.25)


def test_nrmse_mixed_errors():
    # errors 3 and 4: RMSE = sqrt(12.5), observed range = 10
    assert nrmse([0, 10], [3, 14]) == pytest.approx(np.sqrt(12.5) / 10)


def test_nrmse_perfect_simulation():
    assert nrmse([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)


import numpy as np

def snr_db(signal, noise):
    """Signal-to-noise ratio in dB: 10 * log10(P_signal / P_noise).

    Power is the mean squared amplitude of the samples. The mean (DC offset) is
    not removed, and signal is taken to be the signal alone, not signal plus noise.
    """
    signal = np.asarray(signal)
    noise = np.asarray(noise)
    p_signal = np.mean(np.abs(signal.astype(complex)) ** 2)
    p_noise = np.mean(np.abs(noise.astype(complex)) ** 2)
    if p_noise == 0:
        raise ValueError('noise power is zero')
    if p_signal == 0:
        return float('-inf')
    return float(10.0 * np.log10(p_signal / p_noise))


def test_snr_db_amplitude_ratio_ten_is_20_db():
    assert snr_db([10, -10, 10, -10], [1, -1, 1, -1]) == pytest.approx(20.0)


def test_snr_db_equal_power_is_zero():
    assert snr_db([1, -1], [-1, 1]) == pytest.approx(0.0)


def test_snr_db_different_lengths_use_mean_power():
    assert snr_db([2, 2, 2, 2], [1, -1]) == pytest.approx(10 * np.log10(4))


def test_snr_db_zero_noise_raises():
    with pytest.raises(ValueError):
        snr_db([1, 2], [0, 0])


import numpy as np

def rcf(rpm, radius):
    """Relative centrifugal force (multiples of g).

    rpm: rotor speed in revolutions per minute.
    radius: rotor radius in CENTIMETRES.
    Computed as omega**2 * r / g, equivalent to about 1.118e-5 * radius * rpm**2.
    """
    omega = 2.0 * np.pi * np.asarray(rpm, dtype=float) / 60.0
    radius_m = np.asarray(radius, dtype=float) / 100.0
    result = omega ** 2 * radius_m / 9.80665
    return float(result) if np.ndim(result) == 0 else result


def test_rcf_known_value_radius_in_cm():
    assert rcf(1000, 10) == pytest.approx(111.824, rel=1e-4)


def test_rcf_matches_standard_formula():
    assert rcf(13000, 8.4) == pytest.approx(1.118e-5 * 8.4 * 13000 ** 2, rel=1e-3)


def test_rcf_scales_with_speed_squared():
    assert rcf(6000, 10) == pytest.approx(4 * rcf(3000, 10))


def test_rcf_zero_speed():
    assert rcf(0, 10) == pytest.approx(0.0)


import numpy as np

def autocorrelation(x, lag):
    """Sample autocorrelation at a non-negative integer lag.

    Standard estimator: the overall mean is removed, and the lagged sum of
    products is divided by the full sum of squares, with no n / (n - lag)
    correction. This differs from the Pearson correlation of x[:-lag] and x[lag:].
    """
    x = np.asarray(x, dtype=float)
    if not 0 <= lag < x.size:
        raise ValueError('lag must satisfy 0 <= lag < len(x)')
    d = x - x.mean()
    denominator = np.sum(d ** 2)
    if denominator == 0:
        raise ValueError('autocorrelation is undefined for a constant series')
    return float(np.sum(d[:x.size - lag] * d[lag:]) / denominator)


@pytest.mark.parametrize('lag, expected', [(0, 1.0), (1, 0.4), (2, -0.1)])
def test_autocorrelation_known_values(lag, expected):
    # deviations -2, -1, 0, 1, 2; sum of squares 10
    assert autocorrelation([1, 2, 3, 4, 5], lag) == pytest.approx(expected)


def test_autocorrelation_alternating_series():
    assert autocorrelation([1, -1, 1, -1], 1) == pytest.approx(-0.75)


def test_autocorrelation_invalid_lag():
    with pytest.raises(ValueError):
        autocorrelation([1, 2, 3], 3)


import numpy as np

def coefficient_of_variation(x):
    """Coefficient of variation: sample SD (ddof=1) / mean, as a fraction.

    Multiply by 100 for percent. Meaningful for ratio-scale data with a
    non-zero mean; the sign follows the sign of the mean.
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


def test_coefficient_of_variation_scale_invariant():
    assert coefficient_of_variation([20, 40, 60]) == pytest.approx(0.5)


def test_coefficient_of_variation_constant_sample():
    assert coefficient_of_variation([3, 3, 3]) == pytest.approx(0.0)


def test_coefficient_of_variation_zero_mean_raises():
    with pytest.raises(ValueError):
        coefficient_of_variation([-1, 1])

