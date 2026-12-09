import numpy as np
from jaxtyping import Float


def invert_affine_map(
    A: Float[np.ndarray, "d_tgt d_src"],
    ortho: bool = False,
    rcond: float | None = None,
) -> Float[np.ndarray, "d_src d_tgt"]:
    """Return the inverse of affine map ``A`` used for the geometric push.

    Args:
        A: affine map, shape ``(d_tgt, d_src)``.
        ortho: if ``True``, ``A`` is orthogonal and the exact inverse is its
            transpose ``A.T`` -- cheaper and numerically exact, matching how the
            orthogonal Procrustes map is inverted throughout the pipeline. If
            ``False``, use ``np.linalg.inv`` with a ``pinv`` fallback when ``A``
            is singular.
        rcond: if set, the pseudo-inverse dropping singular values below
            ``rcond`` times the largest, which the exact inverse would amplify
            noise along.

    Returns:
        ``A_inv`` of shape ``(d_src, d_tgt)``.
    """
    if ortho:
        return A.T
    if rcond is not None:
        return np.linalg.pinv(A, rcond=rcond)
    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(A)


def geometric_transfer(
    v: Float[np.ndarray, "1 d_src"],
    b: Float[np.ndarray, " 1"],
    A_inv: Float[np.ndarray, "d_src d_tgt"],
    b_A: Float[np.ndarray, "*one d_tgt"],
) -> tuple[Float[np.ndarray, "1 d_tgt"], Float[np.ndarray, " 1"]]:
    """Geometry-push concept vector ``v`` through the inverse map ``A_inv``.

    Args:
        v: source concept weight, shape ``(1, d_src)``.
        b: source decision bias, shape ``(1,)``.
        A_inv: inverse affine map from :func:`invert_affine_map`,
            shape ``(d_src, d_tgt)``.
        b_A: translation of the forward affine map, shape ``(d_tgt,)`` or
            ``(1, d_tgt)``.

    Returns:
        ``(v_geo, b_geo)`` with ``v_geo`` of shape ``(1, d_tgt)`` and the bias
        adjusted to cancel the map's translation.
    """
    if v.shape[1] != A_inv.shape[0]:
        raise ValueError(
            f"v has {v.shape[1]} source dims but A_inv expects {A_inv.shape[0]} "
            f"(A_inv shape {A_inv.shape})."
        )
    v_geo = v @ A_inv
    # b_A.reshape(-1) collapses (d_tgt,) or (1, d_tgt) to a 1-D vector so the
    # product is a scalar row (1,), keeping b_geo the same shape as b.
    b_geo = b - v_geo @ b_A.reshape(-1)
    return v_geo, b_geo
