import numpy as np

def gap_mask(x1: float, x2: float, data: np.ndarray) -> np.ndarray:
    """
    Creates a mask with gaps defined by the x values.
    
    Parameters
    ----------
    x1 : float
        Start of the gap (inclusive).
    x2 : float
        End of the gap (inclusive).
    data : np.ndarray
        Input 2D array (x, y).
        
    Returns
    -------
    np.ndarray
        Mask array (1 for valid data, 0 inside the gap).
    """
    mask = np.ones(len(data[:, 1]))
    mask[(data[:, 0] >= x1) & (data[:, 0] <= x2)] = 0
    return mask
