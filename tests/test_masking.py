import numpy as np

from gap import gap_mask


def test_gap_mask_boundaries_are_inclusive(x):
    mask = gap_mask(4.0, 4.5, np.column_stack((x, np.ones_like(x))))
    inside = (x >= 4.0) & (x <= 4.5)
    assert np.array_equal(mask[inside], np.zeros(inside.sum()))
    assert np.all(mask[~inside] == 1.0)


def test_gap_mask_length_matches_input(signal):
    mask = gap_mask(2.0, 3.0, signal)
    assert mask.shape == (signal.shape[0],)


def test_gap_mask_without_overlap_is_all_ones(x):
    mask = gap_mask(-10.0, -1.0, np.column_stack((x, np.ones_like(x))))
    assert np.all(mask == 1.0)
