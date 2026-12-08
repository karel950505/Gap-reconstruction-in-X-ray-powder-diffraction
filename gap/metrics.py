import numpy as np
from tqdm import tqdm

from .reconstruction import papoulis_gerchberg_dstm
from .smoothing import whittaker_eilers_filter


def calculate_cve(
    ar_signal: np.ndarray,
    cutoff_frequencies: list,
    mask: np.ndarray,
    sampling_percentage: float = 0.8,
    lambda_: float = 1.0,
    num_iterations: int = 2,
    type: str = "hard",
    pg_error: float = 1e-5,
    pg_steps: int = 5000,
    back=None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
):
    """
    Calculates the average Coefficient of Variation Error (CVE) for different cutoff frequencies.
    Optimized version utilizing O(N log N) FFT filtering and sparse matrix solvers.

    Parameters
    ----------
    ar_signal : np.ndarray
        Signal reconstructed by AR model (1D).
    cutoff_frequencies : list
        List of cutoff frequencies to test.
    mask : np.ndarray
        Original known mask (1 for valid, 0 for gap).
    sampling_percentage : float, optional
        Percentage of known data to sample for validation, by default 0.8.
    lambda_ : float, optional
        Smoothing parameter for Whittaker-Eilers filter, by default 1.0.
    num_iterations : int, optional
        Number of random sampling iterations per frequency, by default 2.
    type : str, optional
        Filter type ('hard' or 'soft'), by default 'hard'.
    pg_error : float, optional
        Target error threshold for the Papoulis-Gerchberg loop, by default 1e-5.
    pg_steps : int, optional
        Maximum number of Papoulis-Gerchberg iterations, by default 5000.
    back : np.ndarray, optional
        Optional lower bound (e.g. background) used to clip the reconstruction.
    rng : np.random.Generator, optional
        Random number generator used for sampling. Takes precedence over
        ``seed`` when both are provided.
    seed : int, optional
        Seed used to build a deterministic generator when ``rng`` is None.
        Pass a seed (or ``rng``) to make results reproducible.

    Returns
    -------
    Tuple
        best_cve, best_cutf, best_reconstruction, cve_results,
        all_best_reconstructions, all_reconstructions, all_reconstructions_fourier
    """
    signal_length = len(ar_signal)

    if rng is None:
        rng = np.random.default_rng(seed)

    best_cve = float("inf")
    best_reconstruction = None
    best_cutf = None
    all_best_reconstructions = None

    all_reconstructions: list[np.ndarray] = []
    all_reconstructions_fourier: list[np.ndarray] = []

    cve_results: list[float] = []
    if len(cutoff_frequencies) == 0:
        return (
            best_cve,
            best_cutf,
            best_reconstruction,
            cve_results,
            all_best_reconstructions,
            all_reconstructions,
            all_reconstructions_fourier,
        )

    for cutoff in tqdm(cutoff_frequencies, desc="Calculating average CVE"):
        cve_iterations = []
        reconstructions = []
        reconstructions_fourier = []

        for _ in range(num_iterations):
            # Randomly sample the known data
            sample_mask = (
                rng.choice(
                    [0, 1],
                    size=signal_length,
                    p=[1 - sampling_percentage, sampling_percentage],
                )
                * mask
            )

            # Prepare data for Papoulis reconstruction
            sampled_signal = ar_signal.copy()
            sampled_signal[sample_mask == 0] = 0

            # Papoulis reconstruction
            reconstructed_signal, reconstructed_signal_fourier = papoulis_gerchberg_dstm(
                sampled_signal,
                sample_mask,
                cutoff,
                error=pg_error,
                steps=pg_steps,
                type=type,
                back=back,
            )

            # Smooth the reconstructed signal
            reconstructed_signal, _ = whittaker_eilers_filter(
                reconstructed_signal, lambda_, compute_error=False
            )

            # Calculate CVE
            validation_mask = (sample_mask == 0) & (mask == 1)
            # Avoid division by zero if validation_mask is empty
            if np.any(validation_mask):
                mse = np.mean(
                    (ar_signal[validation_mask] - reconstructed_signal[validation_mask]) ** 2
                )
                cve_iterations.append(np.sqrt(mse))
            else:
                cve_iterations.append(0.0)

            reconstructions.append(reconstructed_signal)
            reconstructions_fourier.append(reconstructed_signal_fourier[-1])

        # Calculate average CVE for the current cutoff frequency
        average_cve = float(np.mean(cve_iterations))
        cve_results.append(average_cve)

        # Update the best reconstruction if the current average CVE is better
        if average_cve < best_cve:
            best_cve = average_cve
            best_reconstruction = np.mean(reconstructions, axis=0)
            all_best_reconstructions = reconstructions
            best_cutf = cutoff

        # Store all reconstructions for the current cutoff frequency for further performance analysis
        all_reconstructions.append(np.mean(reconstructions, axis=0))
        all_reconstructions_fourier.append(np.mean(reconstructions_fourier, axis=0))

    return (
        best_cve,
        best_cutf,
        best_reconstruction,
        cve_results,
        all_best_reconstructions,
        all_reconstructions,
        all_reconstructions_fourier,
    )
