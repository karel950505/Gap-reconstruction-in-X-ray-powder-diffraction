import numpy as np

def bthres(data: np.ndarray) -> np.ndarray:
    """
    Applies Bruckner thresholding to the given data.
    
    Parameters
    ----------
    data : np.ndarray
        A 2D array where the first column is the x-axis and the second is the y-axis.
        
    Returns
    -------
    np.ndarray
        Thresholded data array.
    """
    data_mean = np.mean(data[:, 1])
    data_min = np.min(data[:, 1])
    Ic = data_mean + 2 * (data_mean - data_min)
    return np.column_stack((data[:, 0], np.where(data[:, 1] < Ic, data[:, 1], Ic)))

def bruckner_threshold(data: np.ndarray) -> np.ndarray:
    """
    Wrapper for the Bruckner threshold function.
    """
    return bthres(np.asarray(data))
