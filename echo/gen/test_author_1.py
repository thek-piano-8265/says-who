import numpy as np
import pytest

import numpy as np


def wind_direction(u, v):
    """Meteorological wind direction in degrees [0, 360).

    This is the direction the wind blows FROM, clockwise from north, with
    u positive eastward and v positive northward. Calm wind (u = v = 0)
    has no direction and gives NaN. Accepts scalars or arrays.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    direction = (180.0 + np.degrees(np.arctan2(u, v))) % 360.0
    direction = np.where((u == 0) & (v == 0), np.nan, direction)
    return float(direction) if direction.ndim == 0 else direction


@pytest.mark.parametrize("u, v, expected", [
    (0, -5, 0.0),     # from the north
    (-5, 0, 90.0),    # from the east
    (0, 5, 180.0),    # from the south
    (5, 0, 270.0),    # from the west
    (3, 3, 225.0),    # from the south-west
    (-1, -1, 45.0),   # from the north-east
])
def test_wind_direction_known_directions(u, v, expected):
    assert wind_direction(u, v) == pytest.approx(expected)


def test_wind_direction_array():
    result = wind_direction([0, 5], [5, 0])
    np.testing.assert_allclose(result, [180.0, 270.0])


def test_wind_direction_calm_is_nan():
    assert np.isnan(wind_direction(0, 0))


import numpy as np


def cohens_d(a, b):
    """Cohen's d for two independent groups: (mean(a) - mean(b)) / pooled SD.

    The pooled SD uses the unbiased (n - 1) sample variances, weighted by
    degrees of freedom. No small-sample (Hedges) correction is applied.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 2 or b.size < 2:
        raise ValueError("each group needs at least two measurements")
    dof = a.size + b.size - 2
    pooled_var = ((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / dof
    if pooled_var == 0:
        raise ValueError("pooled standard deviation is zero")
    return float((a.mean() - b.mean()) / np.sqrt(pooled_var))


def test_cohens_d_equal_sizes():
    # both variances are 4, mean difference is 1
    assert cohens_d([2, 4, 6], [1, 3, 5]) == pytest.approx(0.5)


def test_cohens_d_unequal_sizes():
    # pooled variance = (4 * 2.5 + 2 * 4) / 6 = 3, mean difference = -1
    assert cohens_d([1, 2, 3, 4, 5], [2, 4, 6]) == pytest.approx(-1 / np.sqrt(3))


def test_cohens_d_zero_variance_raises():
    with pytest.raises(ValueError):
        cohens_d([1, 1], [2, 2])


import numpy as np


def shannon_diversity(counts):
    """Shannon diversity H' = -sum(p * ln(p)), using the natural log (nats).

    Species with a zero count contribute nothing.
    """
    counts = np.asarray(counts, dtype=float)
    if np.any(counts < 0):
        raise ValueError("counts must be non-negative")
    total = counts.sum()
    if total == 0:
        raise ValueError("counts must not all be zero")
    p = counts[counts > 0] / total
    return float(np.sum(p * np.log(1.0 / p)))


def test_shannon_diversity_even_community():
    assert shannon_diversity([10, 10, 10, 10]) == pytest.approx(np.log(4))


def test_shannon_diversity_uneven_community():
    assert shannon_diversity([1, 3]) == pytest.approx(0.562335, abs=1e-6)


def test_shannon_diversity_single_species():
    assert shannon_diversity([7]) == pytest.approx(0.0)


def test_shannon_diversity_ignores_zeros():
    assert shannon_diversity([5, 0, 5]) == pytest.approx(np.log(2))


def test_shannon_diversity_empty_community_raises():
    with pytest.raises(ValueError):
        shannon_diversity([0, 0])


import numpy as np


def simpson_diversity(counts):
    """Simpson diversity in the Gini-Simpson form, 1 - sum(p**2).

    Ranges from 0 (one species) towards 1 (high diversity). This is not the
    dominance index sum(p**2), the inverse form 1 / sum(p**2), or the
    finite-sample form based on n * (n - 1).
    """
    counts = np.asarray(counts, dtype=float)
    if np.any(counts < 0):
        raise ValueError("counts must be non-negative")
    total = counts.sum()
    if total == 0:
        raise ValueError("counts must not all be zero")
    p = counts / total
    return float(1.0 - np.sum(p ** 2))


def test_simpson_diversity_even_community():
    assert simpson_diversity([10, 10, 10, 10]) == pytest.approx(0.75)


def test_simpson_diversity_uneven_community():
    # 1 - (0.25**2 + 0.75**2)
    assert simpson_diversity([1, 3]) == pytest.approx(0.375)


def test_simpson_diversity_single_species():
    assert simpson_diversity([7]) == pytest.approx(0.0)


def test_simpson_diversity_empty_community_raises():
    with pytest.raises(ValueError):
        simpson_diversity([0, 0])


import numpy as np


def quartiles(x):
    """First and third quartile of a sample, returned as (q1, q3).

    Uses linear interpolation between order statistics (numpy's default,
    Hyndman-Fan type 7). Other quartile conventions can give different
    values for small samples.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        raise ValueError("x must not be empty")
    q1, q3 = np.percentile(x, [25, 75])
    return float(q1), float(q3)


def test_quartiles_odd_length():
    assert quartiles([1, 2, 3, 4, 5]) == pytest.approx((2.0, 4.0))


def test_quartiles_interpolated():
    assert quartiles([1, 2, 3, 4]) == pytest.approx((1.75, 3.25))


def test_quartiles_unsorted_input():
    assert quartiles([4, 1, 3, 2]) == pytest.approx((1.75, 3.25))


def test_quartiles_empty_raises():
    with pytest.raises(ValueError):
        quartiles([])


import numpy as np


def growing_degree_days(tmax, tmin, base):
    """Growing degree days (deg C day) summed over all days.

    Simple averaging method: each day contributes
    max((tmax + tmin) / 2 - base, 0). The daily mean is floored at the base;
    tmax and tmin are not clipped individually and there is no upper cutoff.
    """
    tmax = np.asarray(tmax, dtype=float)
    tmin = np.asarray(tmin, dtype=float)
    if tmax.shape != tmin.shape:
        raise ValueError("tmax and tmin must have the same length")
    daily = np.maximum((tmax + tmin) / 2.0 - base, 0.0)
    return float(daily.sum())


def test_growing_degree_days_sum_with_cold_day():
    # daily contributions: 5, 10 and 0 (mean of 5 is below the base)
    assert growing_degree_days([20, 25, 10], [10, 15, 0], 10) == pytest.approx(15.0)


def test_growing_degree_days_tmin_below_base_not_clipped():
    # mean = 13, so 3 degree days
    assert growing_degree_days([20], [6], 10) == pytest.approx(3.0)


def test_growing_degree_days_all_cold():
    assert growing_degree_days([5, 6], [0, 1], 10) == pytest.approx(0.0)


def test_growing_degree_days_length_mismatch_raises():
    with pytest.raises(ValueError):
        growing_degree_days([20, 21], [10], 10)


import numpy as np


def skewness(x):
    """Moment coefficient of skewness, g1 = m3 / m2**1.5.

    m2 and m3 are central moments with divisor n. No small-sample bias
    correction is applied, so this differs from the adjusted G1 reported by
    some packages, by a factor sqrt(n * (n - 1)) / (n - 2).
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        raise ValueError("x must not be empty")
    dev = x - x.mean()
    m2 = np.mean(dev ** 2)
    if m2 == 0:
        raise ValueError("skewness is undefined for constant data")
    return float(np.mean(dev ** 3) / m2 ** 1.5)


def test_skewness_symmetric():
    assert skewness([1, 2, 3, 4, 5]) == pytest.approx(0.0, abs=1e-12)


def test_skewness_right_skewed():
    # deviations -1, -1, 2: m2 = 2, m3 = 2
    assert skewness([0, 0, 3]) == pytest.approx(1 / np.sqrt(2))


def test_skewness_left_skewed():
    assert skewness([0, 0, -3]) == pytest.approx(-1 / np.sqrt(2))


def test_skewness_constant_raises():
    with pytest.raises(ValueError):
        skewness([2, 2, 2])


import numpy as np


def nrmse(observed, simulated):
    """RMSE divided by the range (max - min) of the observations.

    Returned as a fraction, not a percentage. Other conventions normalise by
    the mean or standard deviation of the observations instead.
    """
    observed = np.asarray(observed, dtype=float)
    simulated = np.asarray(simulated, dtype=float)
    if observed.shape != simulated.shape:
        raise ValueError("observed and simulated must have the same shape")
    if observed.size == 0:
        raise ValueError("inputs must not be empty")
    obs_range = observed.max() - observed.min()
    if obs_range == 0:
        raise ValueError("range of the observations is zero")
    rmse = np.sqrt(np.mean((simulated - observed) ** 2))
    return float(rmse / obs_range)


def test_nrmse_perfect_simulation():
    assert nrmse([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)


def test_nrmse_constant_error():
    # RMSE = 1, observed range = 10
    assert nrmse([0, 10], [1, 9]) == pytest.approx(0.1)


def test_nrmse_normalised_by_observed_range():
    # RMSE = sqrt(9 / 3), observed range = 4
    assert nrmse([2, 4, 6], [2, 4, 9]) == pytest.approx(np.sqrt(3) / 4)


def test_nrmse_constant_observations_raise():
    with pytest.raises(ValueError):
        nrmse([5, 5], [4, 6])


import numpy as np


def snr_db(signal, noise):
    """Signal-to-noise ratio in dB: 10 * log10(P_signal / P_noise).

    Inputs are amplitude samples of the signal alone and the noise alone.
    Power is the mean squared value; the mean (DC offset) is not removed.
    """
    signal = np.asarray(signal)
    noise = np.asarray(noise)
    if signal.size == 0 or noise.size == 0:
        raise ValueError("signal and noise must not be empty")
    p_signal = np.mean(np.abs(signal).astype(float) ** 2)
    p_noise = np.mean(np.abs(noise).astype(float) ** 2)
    if p_signal == 0 or p_noise == 0:
        raise ValueError("signal and noise power must be non-zero")
    return float(10.0 * np.log10(p_signal / p_noise))


def test_snr_db_tenfold_amplitude():
    assert snr_db([10, -10], [1, -1]) == pytest.approx(20.0)


def test_snr_db_equal_power():
    assert snr_db([1, -1, 1, -1], [1, 1]) == pytest.approx(0.0)


def test_snr_db_keeps_dc_offset():
    # power ratio is 4
    assert snr_db([2, 2], [1, 1]) == pytest.approx(6.0206, abs=1e-4)


def test_snr_db_noise_stronger_than_signal():
    assert snr_db([1, -1], [10, -10]) == pytest.approx(-20.0)


def test_snr_db_zero_noise_raises():
    with pytest.raises(ValueError):
        snr_db([1, 2], [0, 0])


def rcf(rpm, radius):
    """Relative centrifugal force (multiples of g).

    rpm is the rotor speed in revolutions per minute and radius is the
    rotor radius in CENTIMETRES: RCF = 1.118e-5 * radius * rpm**2.
    """
    return 1.118e-5 * radius * rpm ** 2


def test_rcf_known_value():
    assert rcf(3000, 10) == pytest.approx(1006.2)


def test_rcf_matches_physics():
    # omega**2 * r / g with the radius converted from cm to m
    omega = 2 * np.pi * 12000 / 60
    expected = omega ** 2 * 0.08 / 9.80665
    assert rcf(12000, 8) == pytest.approx(expected, rel=1e-3)


def test_rcf_quadratic_in_speed():
    assert rcf(2000, 10) == pytest.approx(4 * rcf(1000, 10))


def test_rcf_zero_speed():
    assert rcf(0, 10) == pytest.approx(0.0)


import numpy as np


def autocorrelation(x, lag):
    """Sample autocorrelation at a non-negative integer lag.

    Standard estimator: the overall mean is removed, and the lagged
    products are divided by the full sum of squared deviations. It is not
    rescaled by n / (n - lag), nor is it the Pearson correlation of the two
    overlapping segments.
    """
    x = np.asarray(x, dtype=float)
    if not 0 <= lag < x.size:
        raise ValueError("lag must satisfy 0 <= lag < len(x)")
    dev = x - x.mean()
    denom = np.sum(dev ** 2)
    if denom == 0:
        raise ValueError("autocorrelation is undefined for a constant series")
    return float(np.sum(dev[:x.size - lag] * dev[lag:]) / denom)


def test_autocorrelation_lag_zero():
    assert autocorrelation([1, 3, 2, 5], 0) == pytest.approx(1.0)


@pytest.mark.parametrize("lag, expected", [(1, 0.4), (2, -0.1)])
def test_autocorrelation_linear_series(lag, expected):
    # deviations -2, -1, 0, 1, 2; sum of squares 10
    assert autocorrelation([1, 2, 3, 4, 5], lag) == pytest.approx(expected)


def test_autocorrelation_alternating_series():
    assert autocorrelation([1, -1, 1, -1], 1) == pytest.approx(-0.75)


def test_autocorrelation_invalid_lag_raises():
    with pytest.raises(ValueError):
        autocorrelation([1, 2, 3], 3)


import numpy as np


def coefficient_of_variation(x):
    """Coefficient of variation: sample SD (n - 1 divisor) / mean.

    Returned as a fraction, not a percentage. Only meaningful for
    ratio-scale data; the sign follows the sign of the mean.
    """
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        raise ValueError("x needs at least two values")
    mean = x.mean()
    if mean == 0:
        raise ValueError("coefficient of variation is undefined for zero mean")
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

