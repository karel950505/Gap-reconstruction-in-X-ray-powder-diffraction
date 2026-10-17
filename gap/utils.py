import numpy as np
import scipy.fftpack as fft

def cutf_values(cutf: int, r: int, s: int) -> np.ndarray:
    """
    Creates an array of cut-off frequencies for the Papoulis-Gerchberg DSTM.
    
    Parameters
    ----------
    cutf : int
        Base cut-off frequency.
    r : int
        Number of steps in each direction.
    s : int
        Step size.
        
    Returns
    -------
    np.ndarray
        Array of cut-off frequencies.
    """
    return np.arange(cutf - r * s, cutf + (r + 1) * s, s)

def total_fourier_abs_value(signal: np.ndarray) -> float:
    """
    Calculates the total absolute value of the Fourier spectrum.
    """
    spectrum = fft.idct(signal, norm='ortho')
    return float(np.sum(np.abs(spectrum)))

def frequency_at_drop(spectrum: np.ndarray, percentage: float) -> int:
    """
    Computes the frequency at which the cumulative power in the Fourier space
    reaches a given percentage of the total power.

    Parameters
    ----------
    spectrum : np.ndarray
        The input spectrum (array-like).
    percentage : float
        The percentage of the total power (value between 0 and 1).

    Returns
    -------
    int
        The index of the frequency at which the cumulative power 
        reaches the given percentage.
    """
    cumulative_power = np.cumsum(np.abs(spectrum))
    total_power = np.sum(np.abs(spectrum))
    target_power = total_power * percentage
    
    indices = np.where(cumulative_power >= target_power)[0]
    if len(indices) > 0:
        return int(indices[0])
    return len(spectrum) - 1
