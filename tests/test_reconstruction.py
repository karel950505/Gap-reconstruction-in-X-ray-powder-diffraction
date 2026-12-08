import numpy as np

from gap import (
    ar_reconstruction,
    papoulis_gerchberg_dstm,
    papoulis_gerchberg_step,
)


def test_papoulis_step_restores_known_points(x, y):
    mask = np.ones(x.size)
    mask[(x >= 4.0) & (x <= 4.5)] = 0.0
    datao = y.copy()
    datao[mask == 0] = 0.0

    freq_mask = np.ones(x.size)
    ndata, mse, last = papoulis_gerchberg_step(datao, datao, mask, freq_mask)

    assert np.allclose(ndata[mask == 1], datao[mask == 1])
    assert np.isfinite(mse)
    assert last.shape == datao.shape


def test_papoulis_loop_restores_known_points(x, y):
    mask = np.ones(x.size)
    mask[(x >= 4.0) & (x <= 4.5)] = 0.0
    datao = y.copy()
    datao[mask == 0] = 0.0

    result, history = papoulis_gerchberg_dstm(datao, mask, cutf=10, error=1e-8, steps=50)

    assert result.shape == datao.shape
    assert 1 <= len(history) <= 50
    assert np.allclose(result[mask == 1], datao[mask == 1])


def test_papoulis_soft_filter_has_full_length(x, y):
    mask = np.ones(x.size)
    mask[(x >= 4.0) & (x <= 4.5)] = 0.0
    datao = y.copy()
    datao[mask == 0] = 0.0

    result, history = papoulis_gerchberg_dstm(
        datao, mask, cutf=10, error=1e-8, steps=20, type="soft"
    )
    assert result.shape == datao.shape
    assert history


def test_ar_reconstruction_preserves_known_points(signal):
    x = signal[:, 0]
    mask = np.ones(x.size)
    mask[(x >= 4.0) & (x <= 4.5)] = 0.0

    reconstructed = ar_reconstruction(signal, mask, lags=5)

    assert reconstructed.shape == signal.shape
    assert np.allclose(reconstructed[mask == 1, 1], signal[mask == 1, 1])
    assert np.all(np.isfinite(reconstructed[mask == 0, 1]))
    assert np.allclose(reconstructed[:, 0], signal[:, 0])


def test_ar_reconstruction_handles_multiple_gaps(x, y):
    signal = np.column_stack((x, y))
    mask = np.ones(x.size)
    for low, high in [(2.0, 2.2), (4.0, 4.4), (7.0, 7.1)]:
        mask[(x >= low) & (x <= high)] = 0.0

    reconstructed = ar_reconstruction(signal, mask, lags=5)
    assert np.all(np.isfinite(reconstructed[mask == 0, 1]))
    assert np.allclose(reconstructed[mask == 1, 1], signal[mask == 1, 1])


def test_ar_reconstruction_short_series_fallback(short_signal):
    mask = np.array([1, 1, 0, 0, 1, 1, 1, 1], dtype=float)
    reconstructed = ar_reconstruction(short_signal, mask, lags=10)
    assert np.all(np.isfinite(reconstructed[:, 1]))
    assert np.allclose(reconstructed[mask == 1, 1], short_signal[mask == 1, 1])


def test_ar_reconstruction_no_gap_is_identity(signal):
    mask = np.ones(signal.shape[0])
    reconstructed = ar_reconstruction(signal, mask)
    assert np.array_equal(reconstructed, signal)
