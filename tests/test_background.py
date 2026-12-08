import numpy as np

from gap import bruckner_background, bruckner_threshold, bthres


def test_bthres_clamps_large_peaks():
    data = np.column_stack((np.arange(5, dtype=float), np.array([0.0, 1.0, 2.0, 100.0, 3.0])))
    out = bthres(data)
    ic = data[:, 1].mean() + 2 * (data[:, 1].mean() - data[:, 1].min())
    assert np.allclose(out[:, 0], data[:, 0])
    assert np.all(out[:, 1] <= ic)


def test_bruckner_threshold_matches_bthres(signal):
    assert np.array_equal(bruckner_threshold(signal), bthres(signal))


def test_bruckner_background_shape_and_bounds(signal):
    background = bruckner_background(signal, window=7, times=3)
    assert background.shape == signal.shape
    assert np.allclose(background[:, 0], signal[:, 0])
    assert np.all(background[:, 1] <= signal[:, 1].max() + 1e-12)


def test_bruckner_background_accepts_threshold_flag(signal):
    background = bruckner_background(signal, window=8, times=2, bruckner_thresh=True)
    assert background.shape == signal.shape
    assert np.all(np.isfinite(background))
