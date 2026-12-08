import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import inv, spsolve


def eilers_matrix(lambda_: float, length: int) -> np.ndarray:
    """
    Creates the dense Eilers smoothing matrix.
    Included for backward compatibility; whittaker_eilers_filter uses a sparse approach.
    """
    d = np.diff(np.eye(length), 2, axis=0)
    return np.eye(length) + lambda_ * (d.T @ d)


def whittaker_eilers_filter(
    data: np.ndarray, lambda_: float, compute_error: bool = False
) -> tuple[np.ndarray, float | None]:
    """
    Applies the Whittaker-Eilers smoothing filter to the data.
    Highly optimized using sparse matrices (O(N) vs O(N^3)).

    Parameters
    ----------
    data : np.ndarray
        Data array to be smoothed.
    lambda_ : float
        Smoothing parameter. Larger values result in smoother curves.
    compute_error : bool, optional
        If True, computes the cross-validation error, by default False.
        Computing the error requires sparse matrix inversion (O(N^2)).

    Returns
    -------
    Tuple[np.ndarray, Optional[float]]
        Smoothed data and the calculated error (or None if compute_error is False).

    Raises
    ------
    ValueError
        If ``data`` is not one-dimensional, contains non-finite values, or
        ``lambda_`` is negative.
    """
    data = np.asarray(data)
    if data.ndim != 1:
        raise ValueError("data must be a one-dimensional array")
    if not np.isfinite(data).all():
        raise ValueError("data must contain only finite values")
    if lambda_ < 0:
        raise ValueError("lambda_ must be non-negative")

    if data.size < 3:
        return data.astype(float, copy=True), (0.0 if compute_error else None)

    length = len(data)

    # Create sparse matrix D
    D = sp.diags([1, -2, 1], [0, 1, 2], shape=(length - 2, length))

    # E = I + lambda * D^T D
    E = sp.eye(length) + lambda_ * (D.T @ D)
    E = E.tocsc()

    we = spsolve(E, data)

    error = None
    if compute_error:
        E_inv = inv(E)
        dh = E_inv.diagonal()
        error = float(np.sqrt(np.sum(((data - we) / (1 - dh)) ** 2) / length))

    return we, error


def aux_u(n: float, length: float) -> float:
    """
    Auxiliary function for cross-fading.
    """
    return n / length


def cross_fading(n: float, length: float) -> float:
    """
    Calculates the cross-fading weight for a given position.
    """
    u = aux_u(n, length)
    if u <= 0.5:
        return 1.0 - 4.0 * u**3
    else:
        return ((2.0 - 2.0 * u) ** 3) / 2.0
