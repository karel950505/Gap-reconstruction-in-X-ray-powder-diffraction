import numpy as np
import pytest

from gap import (
    aux_u,
    cross_fading,
    eilers_matrix,
    whittaker_eilers_filter,
)


def test_aux_u_basic():
    assert aux_u(0, 10) == 0.0
    assert aux_u(5, 10) == 0.5


def test_cross_fading_endpoints_and_continuity():
    length = 101
    assert cross_fading(0, length) == pytest.approx(1.0)
    assert cross_fading(length, length) == pytest.approx(0.0)
    left = cross_fading(50, length)
    right = cross_fading(np.nextafter(50, 51), length)
    assert left == pytest.approx(right, abs=0.01)


def test_cross_fading_is_monotonically_decreasing():
    weights = [cross_fading(i, 100) for i in range(0, 101)]
    assert np.all(np.diff(weights) <= 1e-12)


def test_whittaker_eilers_filter_shape_and_error_flag(y):
    smoothed, error = whittaker_eilers_filter(y, lambda_=1.0)
    assert smoothed.shape == y.shape
    assert error is None

    _, error = whittaker_eilers_filter(y, lambda_=1.0, compute_error=True)
    assert isinstance(error, float)


def test_whittaker_eilers_larger_lambda_is_smoother(y):
    rough, _ = whittaker_eilers_filter(y, lambda_=0.1)
    smooth, _ = whittaker_eilers_filter(y, lambda_=1e3)
    assert np.var(np.diff(smooth)) < np.var(np.diff(rough))


def test_whittaker_eilers_short_input_is_returned_unchanged():
    data = np.array([1.0, 2.0])
    out, error = whittaker_eilers_filter(data, lambda_=1.0, compute_error=True)
    assert np.array_equal(out, data)
    assert error == 0.0


def test_whittaker_eilers_rejects_invalid_input(y):
    with pytest.raises(ValueError):
        whittaker_eilers_filter(y, lambda_=-1.0)
    with pytest.raises(ValueError):
        whittaker_eilers_filter(y.reshape(-1, 1), lambda_=1.0)
    bad = y.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError):
        whittaker_eilers_filter(bad, lambda_=1.0)


def test_eilers_matrix_matches_sparse_filter():
    rng = np.random.default_rng(0)
    data = rng.normal(size=30)
    dense = eilers_matrix(2.0, data.size)
    expected = np.linalg.solve(dense, data)
    actual, _ = whittaker_eilers_filter(data, lambda_=2.0)
    assert np.allclose(actual, expected, atol=1e-8)
