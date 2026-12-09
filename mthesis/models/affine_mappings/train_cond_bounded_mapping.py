import torch
from jaxtyping import Float
from torch.utils.data import DataLoader

from mthesis.models.affine_mappings.train_ridge_regression_mapping import (
    train_affine_mapping_with_ridge,
)
from mthesis.utils.loaders import normalize_rows


def project_to_cond_target(
    A: Float[torch.Tensor, "m n"], cond_target: float
) -> Float[torch.Tensor, "m n"]:
    """Return the spectral projection of ``A`` with ``cond <= cond_target``.

    Singular values are clipped into ``[sigma_max / cond_target, sigma_max]``:

        sigma'_j = clip(sigma_j, sigma_max / kappa, sigma_max),
        A' = U diag(sigma') V^T.

    When ``A`` is worse-conditioned than the target (always the case for a
    rank-deficient LS map) the result lands exactly at ``cond_target``; when
    ``A`` is already better-conditioned the clip is a no-op. ``cond_target=1``
    lifts every singular value to ``sigma_max``, i.e. ``sigma_max`` times the
    polar factor ``U V^T`` of ``A``.
    """
    if cond_target < 1.0:
        raise ValueError(f"cond_target must be >= 1; got {cond_target}")
    # float64: the GPU float32 SVD reconstructs too loosely at ResNet dims to
    # hit the target condition number exactly (see train_ortho_mapping).
    dtype = A.dtype
    U, s, Vh = torch.linalg.svd(A.double(), full_matrices=False)
    sigma_max = s.max()
    floor = sigma_max / cond_target
    s_proj = s.clamp(min=floor, max=sigma_max)
    return (U @ torch.diag(s_proj) @ Vh).to(dtype)


def projected_cond(cond_target: float, cond_ls: float) -> float:
    """Condition number :func:`project_to_cond_target` produces from ``A_ls``.

    ``cond_ls`` is the plain ``sigma_max / sigma_min`` of the LS map (``inf``
    when rank-deficient). Shared by the trainer's docstring contract and by
    ``fit_extra_maps.constraints_for_spec`` so validation checks the number
    the clip actually lands on.
    """
    return min(float(cond_target), float(cond_ls))


def refit_bias(
    train_loader: DataLoader,
    A: Float[torch.Tensor, "d_tgt d_src"],
    device: torch.device,
    normalized: bool = False,
) -> Float[torch.Tensor, " d_tgt"]:
    """``b = mean(Y) - A @ mean(X)`` over the map-fitting training set."""
    X = torch.cat([batch[0] for batch in train_loader], dim=0).to(device).float()
    Y = torch.cat([batch[1] for batch in train_loader], dim=0).to(device).float()
    if normalized:
        X, Y = normalize_rows(X), normalize_rows(Y)
    return Y.mean(dim=0) - X.mean(dim=0) @ A.T


def train_affine_mapping_cond_bounded(
    train_loader: DataLoader,
    cond_target: float,
    A_ls: Float[torch.Tensor, "d_tgt d_src"] | None = None,
    device: torch.device | None = None,
    normalized: bool = False,  # fit on L2-row-normalized activations
) -> tuple[Float[torch.Tensor, "d_tgt d_src"], Float[torch.Tensor, " d_tgt"]]:
    """Hard projection of the LS map onto ``cond_target``, then refit ``b``.

    Args:
        train_loader: yields (X, Y) activation batches, same loader the other
            maps of the run are fit on.
        cond_target: target condition number kappa >= 1 of the returned map.
        A_ls: optional pre-fitted LS matrix to project. ``None`` -> fit the
            default ridge map here.
        device: override device; default is the LS matrix's device.
        normalized: when ``A_ls`` is None, fit it on L2-row-normalized
            activations; the bias refit always matches.

    Returns:
        (A, b): A of shape (d_tgt, d_src) with
        ``cond(A) == projected_cond(cond_target, cond(A_ls))``,
        b of shape (d_tgt,), both detached.
    """
    if A_ls is None:
        A_ls, _ = train_affine_mapping_with_ridge(
            train_loader=train_loader, normalized=normalized
        )
    device = device or A_ls.device
    A_ls = A_ls.detach().to(device).float()

    A = project_to_cond_target(A_ls, cond_target=float(cond_target))
    b = refit_bias(train_loader, A, device=device, normalized=normalized)
    return A.detach(), b.detach()
