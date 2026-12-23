import numpy as np
import pytest

import numpy as np

def wind_direction(u, v):
    """Meteorological wind direction: degrees clockwise from north that the wind blows FROM.

    u is the eastward and v the northward component. Result is in [0, 360).
    Calm wind (u = v = 0) has no direction and gives NaN. Accepts scalars or arrays.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    direction = (270.0 - np.degrees(np.arctan2(v, u))) % 360.0
    result = np.where((u == 0) & (v == 0), np.nan, direction)
    return float(result) if result.ndim == 0 else result


@pytest.mark.parametrize('u, v, expected', [
    (0, -1, 0.0),     # from the north
    (-1, 0, 90.0),    # from the east
    (0, 1, 180.0),    # from the south
    (1, 0, 270.0),    # from the west
    (-1, -1, 45.0),   # from the north-east
])
def test_wind_direction_compass_points(u, v, expected):
    assert wind_direction(u, v) == pytest.approx(expected)


def test_wind_direction_array():
    result = wind_direction([0, 1], [1, 0])
    np.testing.assert_allclose(result, [180.0, 270.0])


def test_wind_direction_calm_is_nan():
    assert np.isnan(wind_direction(0, 0))


import numpy as np

def cohens_d(a, b):
    """Cohen's d for two independent groups: (mean(a) - mean(b)) / pooled SD.

    The pooled SD uses the sample variances (ddof=1) weighted by degrees of freedom.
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
    # both sample SDs are 2, mean difference is 1
    assert cohens_d([2, 4, 6], [1, 3, 5]) == pytest.approx(0.5)


def test_cohens_d_sign():
    assert cohens_d([1, 3, 5], [2, 4, 6]) == pytest.approx(-0.5)


def test_cohens_d_unequal_sizes():
    # sums of squares 10 and 2, pooled variance 12 / 5 = 2.4, mean difference 2
    assert cohens_d([1, 2, 3, 4, 5], [0, 2]) == pytest.approx(2 / np.sqrt(2.4))


def test_cohens_d_zero_variance():
    with pytest.raises(ValueError):
        cohens_d([1, 1], [2, 2])


import numpy as np

def shannon_diversity(counts):
    """Shannon diversity H' = -sum(p * ln(p)), using the natural logarithm (nats).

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
    assert shannon_diversity([10, 10, 10, 10]) == pytest.approx(np.log(4))


def test_shannon_diversity_uneven_community():
    assert shannon_diversity([1, 3]) == pytest.approx(0.562335, abs=1e-6)


def test_shannon_diversity_ignores_zeros():
    assert shannon_diversity([1, 0, 3]) == pytest.approx(0.562335, abs=1e-6)


def test_shannon_diversity_single_species():
    assert shannon_diversity([7]) == pytest.approx(0.0)


def test_shannon_diversity_empty_total():
    with pytest.raises(ValueError):
        shannon_diversity([0, 0])


import numpy as np

def simpson_diversity(counts):
    """Simpson diversity as the Gini-Simpson index, 1 - sum(p**2).

    Higher values mean more diversity. This is not the dominance index sum(p**2),
    the inverse index 1 / sum(p**2), or the finite-sample form with n(n-1)/(N(N-1)).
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
    # 1 - (1/16 + 9/16)
    assert simpson_diversity([1, 3]) == pytest.approx(0.375)


def test_simpson_diversity_single_species():
    assert simpson_diversity([7, 0]) == pytest.approx(0.0)


def test_simpson_diversity_empty_total():
    with pytest.raises(ValueError):
        simpson_diversity([0, 0])


import numpy as np

def quartiles(x):
    """First and third quartile (q1, q3) by linear interpolation.

    Uses numpy's default percentile method (Hyndman-Fan type 7, as in R's default
    and Excel QUARTILE.INC). Other quartile conventions can differ for small samples.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        raise ValueError('x must not be empty')
    q1, q3 = np.percentile(x, [25, 75])
    return float(q1), float(q3)


def test_quartiles_exact_positions():
    assert quartiles([1, 2, 3, 4, 5]) == pytest.approx((2.0, 4.0))


def test_quartiles_interpolated():
    assert quartiles([1, 2, 3, 4]) == pytest.approx((1.75, 3.25))


def test_quartiles_unsorted_input():
    assert quartiles([4, 1, 3, 2]) == pytest.approx((1.75, 3.25))


def test_quartiles_empty():
    with pytest.raises(ValueError):
        quartiles([])


import numpy as np

def growing_degree_days(tmax, tmin, base):
    """Growing degree days (deg C day) by the simple averaging method.

    Sums max(0, (tmax + tmin) / 2 - base) over days. Negative daily values are set
    to zero after averaging; tmax and tmin are not individually clipped to the base,
    and no upper temperature cutoff is applied.
    """
    tmax = np.asarray(tmax, dtype=float)
    tmin = np.asarray(tmin, dtype=float)
    if tmax.shape != tmin.shape:
        raise ValueError('tmax and tmin must have the same length')
    daily = (tmax + tmin) / 2.0 - base
    return float(np.sum(np.maximum(daily, 0.0)))


def test_growing_degree_days_sum_with_cold_day():
    # daily values 5, 10 and -5 (counted as 0)
    assert growing_degree_days([20, 25, 10], [10, 15, 0], 10) == pytest.approx(15.0)


def test_growing_degree_days_tmin_below_base():
    # the mean is 12, so 2 degree days; tmin is not raised to the base
    assert growing_degree_days([20], [4], 10) == pytest.approx(2.0)


def test_growing_degree_days_all_cold():
    assert growing_degree_days([5, 6], [0, 1], 10) == pytest.approx(0.0)


def test_growing_degree_days_length_mismatch():
    with pytest.raises(ValueError):
        growing_degree_days([20, 25], [10], 10)


import numpy as np

def skewness(x):
    """Adjusted Fisher-Pearson sample skewness G1.

    G1 = sqrt(n(n-1)) / (n-2) * m3 / m2**1.5, with m2 and m3 the central moments
    (divided by n). Same as Excel SKEW and scipy.stats.skew(x, bias=False);
    scipy's default (bias=True) omits the sample-size factor.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 3:
        raise ValueError('at least three values are required')
    if np.all(x == x.flat[0]):
        raise ValueError('skewness is undefined for constant data')
    d = x - x.mean()
    g1 = np.mean(d ** 3) / np.mean(d ** 2) ** 1.5
    return float(np.sqrt(n * (n - 1)) / (n - 2) * g1)


def test_skewness_symmetric():
    assert skewness([1, 2, 3, 4, 5]) == pytest.approx(0.0, abs=1e-12)


def test_skewness_right_skewed():
    # m2 = 2, m3 = 2, g1 = 1/sqrt(2), times sqrt(6) gives sqrt(3)
    assert skewness([0, 0, 3]) == pytest.approx(np.sqrt(3))


def test_skewness_left_skewed():
    assert skewness([0, 0, -3]) == pytest.approx(-np.sqrt(3))


def test_skewness_constant():
    with pytest.raises(ValueError):
        skewness([2, 2, 2])


import numpy as np

def nrmse(observed, simulated):
    """RMSE divided by the range (max - min) of the observations, as a fraction.

    Other conventions normalise by the mean or standard deviation of the
    observations, so state the range normalisation when reporting the value.
    """
    observed = np.asarray(observed, dtype=float)
    simulated = np.asarray(simulated, dtype=float)
    if observed.shape != simulated.shape:
        raise ValueError('observed and simulated must have the same shape')
    if observed.size == 0:
        raise ValueError('inputs must not be empty')
    value_range = observed.max() - observed.min()
    if value_range == 0:
        raise ValueError('range of the observations is zero')
    rmse = np.sqrt(np.mean((simulated - observed) ** 2))
    return float(rmse / value_range)


def test_nrmse_constant_offset():
    # RMSE 1, observed range 10
    assert nrmse([0, 5, 10], [1, 6, 11]) == pytest.approx(0.1)


def test_nrmse_single_error():
    # RMSE sqrt(9 / 3), observed range 4
    assert nrmse([2, 4, 6], [2, 4, 9]) == pytest.approx(np.sqrt(3) / 4)


def test_nrmse_perfect_simulation():
    assert nrmse([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)


def test_nrmse_constant_observations():
    with pytest.raises(ValueError):
        nrmse([2, 2], [1, 3])


import numpy as np

def snr_db(signal, noise):
    """Signal-to-noise ratio in dB: 10 * log10(P_signal / P_noise).

    Inputs are amplitude samples and power is the mean square. The mean is not
    removed, so any DC offset counts as power. `signal` should be the signal alone,
    not signal plus noise.
    """
    signal = np.asarray(signal)
    noise = np.asarray(noise)
    if signal.size == 0 or noise.size == 0:
        raise ValueError('inputs must not be empty')
    p_signal = np.mean(np.abs(signal).astype(float) ** 2)
    p_noise = np.mean(np.abs(noise).astype(float) ** 2)
    if p_signal == 0 or p_noise == 0:
        raise ValueError('signal and noise power must be positive')
    return float(10.0 * np.log10(p_signal / p_noise))


def test_snr_db_amplitude_ratio_ten():
    assert snr_db([10, -10], [1, -1]) == pytest.approx(20.0)


def test_snr_db_equal_power():
    assert snr_db([1, -1, 1], [-1, 1]) == pytest.approx(0.0)


def test_snr_db_offset_counts_as_power():
    assert snr_db([2, 2], [1, 1]) == pytest.approx(6.0206, abs=1e-4)


def test_snr_db_zero_noise():
    with pytest.raises(ValueError):
        snr_db([1, 2], [0, 0])


import numpy as np

def rcf(rpm, radius):
    """Relative centrifugal force (multiples of g): 1.118e-5 * radius * rpm**2.

    radius is the rotor radius in CENTIMETRES and rpm is revolutions per minute.
    Accepts scalars or arrays.
    """
    rpm = np.asarray(rpm, dtype=float)
    radius = np.asarray(radius, dtype=float)
    if np.any(radius < 0):
        raise ValueError('radius must be non-negative')
    result = 1.118e-5 * radius * rpm ** 2
    return float(result) if result.ndim == 0 else result


def test_rcf_known_values():
    assert rcf(1000, 10) == pytest.approx(111.8)
    assert rcf(3000, 10) == pytest.approx(1006.2)


def test_rcf_matches_physics():
    # omega^2 * r / g with r = 0.08 m
    omega = 2 * np.pi * 12000 / 60
    assert rcf(12000, 8) == pytest.approx(omega ** 2 * 0.08 / 9.80665, rel=1e-3)


def test_rcf_array():
    np.testing.assert_allclose(rcf([0, 1000, 2000], 10), [0.0, 111.8, 447.2])


def test_rcf_negative_radius():
    with pytest.raises(ValueError):
        rcf(1000, -1)


import numpy as np

def autocorrelation(x, lag):
    """Sample autocorrelation at a non-negative integer lag.

    r_k = sum((x[t] - m) * (x[t+k] - m)) / sum((x[t] - m)**2), with m the mean of the
    whole series. This is the standard (biased) ACF estimator, not the Pearson
    correlation of the two overlapping segments.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError('x must be one-dimensional')
    if lag != int(lag) or lag < 0 or lag >= x.size:
        raise ValueError('lag must be an integer with 0 <= lag < len(x)')
    lag = int(lag)
    if np.all(x == x[0]):
        raise ValueError('autocorrelation is undefined for a constant series')
    d = x - x.mean()
    return float(np.sum(d[:x.size - lag] * d[lag:]) / np.sum(d ** 2))


@pytest.mark.parametrize('lag, expected', [
    (0, 1.0),
    (1, 0.4),    # 4 / 10
    (2, -0.1),   # -1 / 10
])
def test_autocorrelation_linear_series(lag, expected):
    assert autocorrelation([1, 2, 3, 4, 5], lag) == pytest.approx(expected)


def test_autocorrelation_alternating_series():
    assert autocorrelation([1, -1, 1, -1], 1) == pytest.approx(-0.75)


@pytest.mark.parametrize('lag', [-1, 3])
def test_autocorrelation_invalid_lag(lag):
    with pytest.raises(ValueError):
        autocorrelation([1, 2, 3], lag)


def test_autocorrelation_constant_series():
    with pytest.raises(ValueError):
        autocorrelation([2, 2, 2], 1)


import numpy as np

def coefficient_of_variation(x):
    """Coefficient of variation: sample SD (ddof=1) divided by the mean.

    Returned as a fraction, not a percentage. Meaningful for ratio-scale data;
    a negative mean gives a negative result.
    """
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        raise ValueError('at least two values are required')
    mean = x.mean()
    if mean == 0:
        raise ValueError('mean is zero')
    return float(x.std(ddof=1) / mean)


def test_coefficient_of_variation_known_value():
    # sample SD 2, mean 4
    assert coefficient_of_variation([2, 4, 6]) == pytest.approx(0.5)


def test_coefficient_of_variation_scale_invariant():
    assert coefficient_of_variation([20, 40, 60]) == pytest.approx(0.5)


def test_coefficient_of_variation_no_spread():
    assert coefficient_of_variation([3, 3, 3]) == pytest.approx(0.0)


def test_coefficient_of_variation_zero_mean():
    with pytest.raises(ValueError):
        coefficient_of_variation([-1, 1])

