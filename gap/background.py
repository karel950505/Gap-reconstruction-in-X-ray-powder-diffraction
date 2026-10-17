import numpy as np
from .threshold import bthres

def bruckner_background(data: np.ndarray, window: int, times: int, bruckner_thresh: bool = False) -> np.ndarray:
    """
    Estimates background using the Bruckner method.
    Optimized for speed using vectorized convolutions.
    
    Parameters
    ----------
    data : np.ndarray
        Input 2D array (x, y).
    window : int
        Window size for the moving average.
    times : int
        Number of iterations to apply the background estimation.
    bruckner_thresh : bool, optional
        Whether to apply Bruckner thresholding first, by default False.
        
    Returns
    -------
    np.ndarray
        Estimated background array.
    """
    data = np.asarray(data)
    
    if bruckner_thresh:
        dataX, dataI = bthres(data).T
    else:
        dataX, dataI = data.T

    ldata = len(dataI)
    win = window if window % 2 != 0 else window + 1
    win2f = win // 2
    win2c = (win + 1) // 2

    kernel = np.ones(win) / win

    for _ in range(times):
        padded = np.pad(dataI, (win2f, win2f), mode='edge')
        means = np.convolve(padded, kernel, mode='valid')
        shifted = padded[win2c : win2c + ldata]
        dataI = np.minimum(shifted, means)

    return np.column_stack((dataX, dataI))
