import numpy as np

from gap import cutf_values, frequency_at_drop, total_fourier_abs_value


def test_cutf_values_range():
    assert np.array_equal(cutf_values(10, 2, 3), np.arange(4, 19, 3.0))


def test_total_fourier_abs_value_is_nonnegative(y):
    value = total_fourier_abs_value(y)
    assert isinstance(value, float)
    assert value >= 0.0


def test_frequency_at_drop_endpoints():
    spectrum = np.ones(4)
    assert frequency_at_drop(spectrum, 0.0) == 0
    assert frequency_at_drop(spectrum, 1.0) == 3


def test_frequency_at_drop_is_monotonic(y):
    values = [frequency_at_drop(y, p) for p in (0.1, 0.5, 0.9, 1.0)]
    assert values == sorted(values)


def test_frequency_at_drop_all_zero_spectrum():
    assert frequency_at_drop(np.zeros(5), 0.5) == 0
