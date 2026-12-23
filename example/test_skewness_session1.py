import numpy as np
import pytest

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
