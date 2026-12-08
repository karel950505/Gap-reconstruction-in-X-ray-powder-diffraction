import numpy as np

from gap import calculate_cve


def _cve_inputs(x, y):
    mask = np.ones(x.size)
    mask[(x >= 4.0) & (x <= 4.5)] = 0.0
    return y.copy(), mask


def test_calculate_cve_returns_expected_tuple(x, y):
    ar_signal, mask = _cve_inputs(x, y)
    out = calculate_cve(
        ar_signal,
        [3, 4, 5],
        mask,
        num_iterations=1,
        pg_steps=20,
        seed=42,
    )
    assert len(out) == 7
    best_cve, best_cutf, best_reconstruction, cve_results, all_best, all_rec, all_fourier = out
    assert best_cutf in (3, 4, 5)
    assert best_reconstruction.shape == ar_signal.shape
    assert len(cve_results) == 3
    assert len(all_rec) == 3
    assert len(all_fourier) == 3
    assert all_best is not None
    assert np.isfinite(best_cve)


def test_calculate_cve_is_reproducible_with_seed(x, y):
    ar_signal, mask = _cve_inputs(x, y)
    kwargs = dict(num_iterations=1, pg_steps=20, seed=123)
    first = calculate_cve(ar_signal, [3, 4, 5], mask, **kwargs)
    second = calculate_cve(ar_signal, [3, 4, 5], mask, **kwargs)
    assert first[1] == second[1]
    assert np.allclose(first[3], second[3])
    assert np.allclose(first[2], second[2])


def test_calculate_cve_empty_cutoffs(x, y):
    ar_signal, mask = _cve_inputs(x, y)
    out = calculate_cve(ar_signal, [], mask, seed=0)
    assert len(out) == 7
    best_cve, best_cutf, best_reconstruction, cve_results, all_best, all_rec, all_fourier = out
    assert best_cve == float("inf")
    assert best_cutf is None
    assert best_reconstruction is None
    assert cve_results == []
    assert all_best is None
    assert all_rec == []
    assert all_fourier == []
