"""Shared heatmap-comparison metrics for the MLP and ResNet explanation scripts.

Complements the cosine similarity computed inline in the explanation scripts:
Spearman compares only the *ranking* of pixels, so it is invariant to any
monotone rescaling of the attributions and less dominated by the few
highest-magnitude pixels than cosine.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import spearmanr


def spearman_corr(a: np.ndarray | torch.Tensor, b: np.ndarray | torch.Tensor) -> float:
    """Spearman rank correlation between two heatmaps (any equal shape).

    Accepts numpy arrays or CPU torch tensors; both are flattened. Ties get
    average ranks (relevant for the zero-padded regions of the ResNet
    common-frame heatmaps). Returns NaN when either heatmap is constant, where
    rank correlation is undefined.
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"heatmap shapes differ: {a.shape} vs {b.shape}")
    if np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    # scipy declares the result as a bare tuple, hiding .statistic.
    return float(spearmanr(a, b).statistic)  # pyright: ignore[reportAttributeAccessIssue]
