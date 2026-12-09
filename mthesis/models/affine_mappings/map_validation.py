"""Validates spectral constraints on trained affine maps post-fit.

Fails loudly if matrices violate orthogonality, rank, or condition number limits.
Acts as the single source of truth for numerical SVD thresholds (ortho Frobenius
residuals, rank cutoff, absolute singularity guard, and condition slack).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from loguru import logger

RANK_REL_TOL = 1e-6
SIGMA_MIN_ABS = 1e-6
ORTHO_FRO_TOL = 1e-3
NON_ORTHO_FRO_MIN = 1e-1
SPECTRAL_REL_TOL = 1e-3


class MapValidationError(RuntimeError):
    """A trained/constructed affine map violates its declared constraints."""


@dataclass
class SpectralStats:
    """SVD-derived facts about one map, as reported in the experiment summary."""

    d_tgt: int
    d_src: int
    sigma_min: float
    sigma_max: float
    rank: int
    is_full_rank: bool
    condition_number: float  # sigma_max / sigma_min; inf if numerically singular
    ortho_residual: float  # ||A^T A - I||_F / sqrt(d_src)


@dataclass
class MapConstraints:
    """Declared constraints of one map type; ``None`` fields are unchecked."""

    orthogonal: bool | None = None  # True: must be ortho, False: must NOT be
    full_rank: bool | None = None
    cond_min: float | None = None
    cond_max: float | None = None
    # Absolute floor on sigma_min. ``full_rank`` only rules out numerical
    # singularity (SIGMA_MIN_ABS = 1e-6); this is what a map claiming a
    # *meaningful* spectral floor must satisfy.
    sigma_min_min: float | None = None


def spectral_stats(A: torch.Tensor) -> SpectralStats:
    """Compute the summary spectrum of ``A`` (shape (d_tgt, d_src)).

    Runs in float64 so the check measures the *stored matrix*, not float32
    round-off of the check itself (the float32 storage floor is ~3e-7
    normalized at d = 2048, far below every tolerance).
    """
    A = A.detach().double()
    d_tgt, d_src = int(A.shape[0]), int(A.shape[1])
    s = torch.linalg.svdvals(A)
    sigma_min, sigma_max = float(s.min()), float(s.max())
    rank = int((s > RANK_REL_TOL * sigma_max).sum())
    # Guard the division: below SIGMA_MIN_ABS the map is numerically singular
    # and the condition number is meaningless -> report inf.
    cond = sigma_max / sigma_min if sigma_min > SIGMA_MIN_ABS else float("inf")
    I_src = torch.eye(d_src, device=A.device, dtype=A.dtype)
    ortho_res = float(torch.linalg.norm(A.T @ A - I_src)) / d_src**0.5
    return SpectralStats(
        d_tgt=d_tgt,
        d_src=d_src,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        rank=rank,
        is_full_rank=(rank == min(d_src, d_tgt)) and sigma_min > SIGMA_MIN_ABS,
        condition_number=cond,
        ortho_residual=ortho_res,
    )


def effective_condition_number(A: torch.Tensor, rel_tol: float = RANK_REL_TOL) -> float:
    """Condition number of ``A`` ignoring numerically-zero directions.

    When ``A`` is rank-deficient ``sigma_min == 0`` and the plain condition
    number ``sigma_max / sigma_min`` is infinite. This drops singular values
    ``<= rel_tol * sigma_max`` before taking the ratio, so a rank-deficient LS
    map still yields a finite number to calibrate or compare against.
    """
    s = torch.linalg.svdvals(A.detach().double())
    sigma_max = float(s.max())
    above = s[s > rel_tol * sigma_max]
    return sigma_max / float(above.min())


def validate_map(
    A: torch.Tensor, constraints: MapConstraints, name: str
) -> SpectralStats:
    """Check ``A`` against ``constraints``; raise :class:`MapValidationError`.

    Returns the computed :class:`SpectralStats` so callers can log/persist them
    without a second SVD.
    """
    stats = spectral_stats(A)
    problems: list[str] = []

    if constraints.orthogonal is True and stats.ortho_residual > ORTHO_FRO_TOL:
        problems.append(
            f"expected orthogonal: ||A^T A - I||_F/sqrt(d) = "
            f"{stats.ortho_residual:.3e} > {ORTHO_FRO_TOL:.1e}"
        )
    if constraints.orthogonal is False and stats.ortho_residual < NON_ORTHO_FRO_MIN:
        problems.append(
            f"expected non-orthogonal: ||A^T A - I||_F/sqrt(d) = "
            f"{stats.ortho_residual:.3e} < {NON_ORTHO_FRO_MIN:.1e}"
        )
    if constraints.full_rank is True and not stats.is_full_rank:
        problems.append(
            f"expected full rank {min(stats.d_src, stats.d_tgt)}: rank = "
            f"{stats.rank} (sigma_i > {RANK_REL_TOL:.1e}*sigma_max), "
            f"sigma_min = {stats.sigma_min:.3e} (abs guard {SIGMA_MIN_ABS:.1e})"
        )
    if constraints.sigma_min_min is not None and not (
        stats.sigma_min >= constraints.sigma_min_min
    ):
        problems.append(
            f"sigma_min {stats.sigma_min:.4g} < required floor "
            f"{constraints.sigma_min_min:.4g} "
            f"(sigma_min/sigma_max = {stats.sigma_min / stats.sigma_max:.4g})"
        )
    if constraints.cond_min is not None and not (
        stats.condition_number >= constraints.cond_min
    ):
        problems.append(
            f"condition number {stats.condition_number:.3f} < "
            f"required minimum {constraints.cond_min}"
        )
    if constraints.cond_max is not None and not (
        stats.condition_number <= constraints.cond_max
    ):
        problems.append(
            f"condition number {stats.condition_number:.3f} > "
            f"allowed maximum {constraints.cond_max}"
        )

    if problems:
        raise MapValidationError(
            f"Affine map '{name}' failed validation:\n  - " + "\n  - ".join(problems)
        )
    logger.info(
        f"[map-check] {name}: rank {stats.rank}/{min(stats.d_src, stats.d_tgt)}, "
        f"sigma [{stats.sigma_min:.4g}, {stats.sigma_max:.4g}], "
        f"cond {stats.condition_number:.4g}, "
        f"ortho-residual {stats.ortho_residual:.3e} -- OK"
    )
    return stats
