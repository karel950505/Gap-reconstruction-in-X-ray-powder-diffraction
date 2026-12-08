"""
Gap Filling Library
===================

A comprehensive library for signal processing, background estimation, and missing data
imputation using techniques such as Papoulis-Gerchberg and Autoregressive models.
"""

from .background import bruckner_background
from .masking import gap_mask
from .metrics import calculate_cve
from .reconstruction import ar_reconstruction, papoulis_gerchberg_dstm, papoulis_gerchberg_step
from .smoothing import aux_u, cross_fading, eilers_matrix, whittaker_eilers_filter
from .threshold import bruckner_threshold, bthres
from .utils import cutf_values, frequency_at_drop, total_fourier_abs_value

__version__ = "0.1.0"

__all__ = [
    "bthres",
    "bruckner_threshold",
    "bruckner_background",
    "gap_mask",
    "papoulis_gerchberg_dstm",
    "papoulis_gerchberg_step",
    "ar_reconstruction",
    "eilers_matrix",
    "whittaker_eilers_filter",
    "cross_fading",
    "aux_u",
    "calculate_cve",
    "cutf_values",
    "total_fourier_abs_value",
    "frequency_at_drop",
]
