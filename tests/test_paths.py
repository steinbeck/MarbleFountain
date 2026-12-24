import numpy as np
from fountain.paths import enforce_descent, min_gap


def bumpy():
    x = np.linspace(0, 300, 101)
    return np.array([x, 0*x, 100 - 0.14*x + 1.5*np.sin(x/6)])


def test_slope_is_at_least_the_minimum():
    p = enforce_descent(bumpy(), 0.03)
    slope = -np.diff(p[2])/np.hypot(np.diff(p[0]), np.diff(p[1]))
    assert slope.min() >= 0.03 - 1e-9


def test_changes_stay_small_and_xy_is_untouched():
    old = bumpy()
    new = enforce_descent(old, 0.03)
    assert np.abs(new[2] - old[2]).max() < 3.0
    assert np.array_equal(new[:2], old[:2])


def test_good_path_is_not_changed():
    x = np.linspace(0, 300, 101)
    good = np.array([x, 0*x, 100 - 0.14*x])
    assert np.allclose(enforce_descent(good), good)


def test_min_gap_finds_the_closest_pair():
    x = np.linspace(0, 300, 101)
    a = np.array([x, 0*x, 100 - 0.1*x])
    assert min_gap([a, a + [[0], [9], [0]], a + [[0], [30], [0]]]) == 9
