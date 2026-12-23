import numpy as np
import pytest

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
