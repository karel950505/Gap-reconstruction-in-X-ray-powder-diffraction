import numpy as np
import scipy.fftpack as fft
from statsmodels.tsa.ar_model import AutoReg
from typing import Tuple, List, Optional
from .smoothing import cross_fading


def papoulis_gerchberg_step(
    data: np.ndarray, datao: np.ndarray, mask: np.ndarray, freq_mask: np.ndarray, back: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    Performs a single step of the Papoulis-Gerchberg algorithm.
    Optimized version taking freq_mask instead of a dense matrix.
    """
    freq_domain = fft.idct(data, norm="ortho")
    filtered_freq = freq_domain * freq_mask
    ndata = fft.dct(filtered_freq, norm="ortho")

    if back is not None:
        ndata = np.where(ndata > back, ndata, back)

    last_ndata = ndata.copy()

    # Restore known data
    ndata = ndata + mask * (datao - ndata)

    mse = float(np.mean((data - ndata) ** 2))
    return ndata, mse, last_ndata


def papoulis_gerchberg_dstm(
    datao: np.ndarray,
    mask: np.ndarray,
    cutf: int,
    error: float,
    steps: int,
    type: str = "hard",
    dct=None,
    back: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Applies Papoulis-Gerchberg algorithm for signal reconstruction.
    Optimized to use O(N log N) FFT operations instead of O(N^2) explicit matrix multiplications.

    Parameters
    ----------
    datao : np.ndarray
        Original data signal (1D).
    mask : np.ndarray
        Boolean mask of valid points (1 for known, 0 for gap).
    cutf : int
        Cutoff frequency index.
    error : float
        Target error threshold to stop iterations early.
    steps : int
        Maximum number of iterations.
    type : str, optional
        Filter type ('hard' or 'soft'), by default 'hard'.
    dct : np.ndarray, optional
        Ignored. Kept for backward compatibility.

    Returns
    -------
    Tuple[np.ndarray, List[np.ndarray]]
        Final reconstructed signal and history of inverse-transformed signals.
    """
    len_data = len(datao)

    # Pre-build frequency filter mask
    if type == "soft":
        ll = max(0, len_data - 2 * cutf - 1)
        freq_mask = np.concatenate((np.ones(cutf + 1), np.zeros(ll), np.ones(cutf)))
    else:
        ll = max(0, len_data - cutf - 1)
        freq_mask = np.concatenate((np.ones(cutf + 1), np.zeros(ll)))

    if len(freq_mask) < len_data:
        freq_mask = np.pad(freq_mask, (0, len_data - len(freq_mask)))
    elif len(freq_mask) > len_data:
        freq_mask = freq_mask[:len_data]

    ndata_history = []
    current_data = datao.copy()

    for step in range(steps):
        current_data, mse, last_ndata = papoulis_gerchberg_step(
            current_data, datao, mask, freq_mask, back=back
        )
        ndata_history.append(last_ndata)
        if mse <= error:
            break

    return current_data, ndata_history


def ar_reconstruction(data: np.ndarray, mask: np.ndarray, lags: int = 30) -> np.ndarray:
    """
    Reconstructs missing values in the data using autoregressive models.
    Handles multiple gaps in the data.

    Parameters
    ----------
    data : np.ndarray
        Input 2D array (x, y).
    mask : np.ndarray
        Mask indicating gaps (0 for gap, 1 for data).
    lags : int, optional
        Number of lags to use for the AutoReg model, by default 30.

    Returns
    -------
    np.ndarray
        Reconstructed data array.
    """
    dy = data[:, 1]
    data_temp = np.copy(data)

    # Find all contiguous regions where mask == 0 (gaps)
    in_gap = False
    gap_starts = []
    gap_ends = []

    for i, m in enumerate(mask):
        if not in_gap and m == 0:
            in_gap = True
            gap_starts.append(i)
        elif in_gap and m == 1:
            in_gap = False
            gap_ends.append(i - 1)

    if in_gap:
        gap_ends.append(len(mask) - 1)

    for startpos, endpos in zip(gap_starts, gap_ends):
        # Prepare data for the forward and backward AR models
        known_data_before = dy[:startpos]
        known_data_after = dy[endpos + 1 :]

        # Forward prediction
        if len(known_data_before) > lags:
            model_forward = AutoReg(known_data_before, lags=lags)
            model_forward_fit = model_forward.fit()
            pred_forward = model_forward_fit.predict(
                start=len(known_data_before),
                end=len(known_data_before) + (endpos - startpos),
            )
        else:
            pred_forward = np.full(
                endpos - startpos + 1,
                known_data_before[-1] if len(known_data_before) > 0 else 0,
            )

        # Backward prediction
        if len(known_data_after) > lags:
            model_backward = AutoReg(known_data_after[::-1], lags=lags)
            model_backward_fit = model_backward.fit()
            pred_backward = model_backward_fit.predict(
                start=len(known_data_after),
                end=len(known_data_after) + (endpos - startpos),
            )
            pred_backward = pred_backward[::-1]
        else:
            pred_backward = np.full(
                endpos - startpos + 1,
                known_data_after[0] if len(known_data_after) > 0 else 0,
            )

        # Combine forward and backward predictions using cross-fading
        length = endpos - startpos + 1
        for i in range(length):
            fade_weight = cross_fading(i, length)
            data_temp[startpos + i, 1] = (
                fade_weight * pred_forward[i] + (1 - fade_weight) * pred_backward[i]
            )

    return data_temp
