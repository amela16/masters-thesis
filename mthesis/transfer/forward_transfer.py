import numpy as np
from jaxtyping import Float


def forward_transfer(
    v: Float[np.ndarray, "1 d_src"],
    b: Float[np.ndarray, " 1"],
    A: Float[np.ndarray, "d_tgt d_src"],
) -> tuple[Float[np.ndarray, "1 d_tgt"], Float[np.ndarray, " 1"]]:
    """Forward-push concept vector ``v`` through affine map ``A``.

    Args:
        v: source concept weight, shape ``(1, d_src)``.
        b: source decision bias, shape ``(1,)``. Returned unchanged.
        A: affine map, shape ``(d_tgt, d_src)`` (``x @ A.T + b_A`` convention).

    Returns:
        ``(v_fwd, b)`` with ``v_fwd`` of shape ``(1, d_tgt)``.
    """
    if v.shape[1] != A.shape[1]:
        raise ValueError(
            f"v has {v.shape[1]} source dims but A expects {A.shape[1]} "
            f"(A shape {A.shape})."
        )
    v_fwd = v @ A.T
    return v_fwd, b
