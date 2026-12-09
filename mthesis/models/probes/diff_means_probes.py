"""Difference-of-means concept probe.

v_mean = mean(X[y == 1]) - mean(X[y == 0])              (shape (1, dim))
"""

import numpy as np
from jaxtyping import Float, Real


def diff_of_means(
    X: Float[np.ndarray, "n d"], y: Real[np.ndarray, "n ..."]
) -> Float[np.ndarray, "1 d"]:
    """Class-mean-difference direction.

    Args:
        X: activations, shape ``(N, dim)``.
        y: binary labels in ``{0, 1}``, shape ``(N,)``.

    Returns:
        ``v_mean`` of shape ``(1, dim)`` (row vector, matching the logistic
        probe's ``coef_``).
    """
    y = np.asarray(y).reshape(-1)
    pos_mask = y == 1
    neg_mask = y == 0
    if not pos_mask.any() or not neg_mask.any():
        raise ValueError("diff_of_means needs both a positive and a negative class.")
    mu_pos = X[pos_mask].mean(axis=0)
    mu_neg = X[neg_mask].mean(axis=0)
    return (mu_pos - mu_neg).reshape(1, -1)


def train_diff_means_probe(
    X: Float[np.ndarray, "n d"],
    y: Real[np.ndarray, "n ..."],
) -> tuple[Float[np.ndarray, "1 d"], Float[np.ndarray, " 1"]]:
    """Fit a difference-of-means probe.

    Returns ``(v, b)`` where ``v`` is the class-mean-difference direction of
    shape ``(1, dim)`` and ``b`` is a zero bias of shape ``(1,)`` -- the
    ``v``/``b`` pair persisted to the ``*_vmean.npz`` files.
    """
    v = diff_of_means(X, y)
    b = np.zeros(1, dtype=v.dtype)
    return v, b
