"""Fits and validates optional extra affine maps (cond, random, identity)
configured under `extra_maps` alongside default LS and Ortho maps.
Supports L2 row-normalization and validates all matrices before saving.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mthesis.models.affine_mappings.map_validation import (
    SPECTRAL_REL_TOL,
    MapConstraints,
    SpectralStats,
    spectral_stats,
    validate_map,
)
from mthesis.models.affine_mappings.specs import (
    CondMap,
    ExtraMapSpec,
    ExtraMapSpecs,
    IdentityMap,
    RandomMap,
)
from mthesis.models.affine_mappings.train_cond_bounded_mapping import (
    projected_cond,
    train_affine_mapping_cond_bounded,
)
from mthesis.utils.save import save_affine_mapping

# Constraints of the two base maps (checked right after fitting, like extras).
LS_CONSTRAINTS = MapConstraints()  # report-only: LS may be rank-deficient
ORTHO_CONSTRAINTS = MapConstraints(orthogonal=True, full_rank=True)


def constraints_for_spec(
    spec: ExtraMapSpec, cond_ls: float | None = None
) -> MapConstraints:
    """Declared constraints implied by one ``extra_maps`` entry.
    * ``cond``: ``cond == projected_cond(cond_target, cond_ls)`` -- the clip
      is exact, so the map is checked against the number it lands on.
      ``cond_ls`` is the plain condition number of the LS map being
      projected; without it only ``cond_target`` is required as an upper
      bound. ``cond_target=1`` yields a scaled orthogonal matrix, so
      (non-)orthogonality is left unchecked for cond maps.

    ``SPECTRAL_REL_TOL`` is the slack allowed, covering float32 storage of a
    float64 projection.
    """
    if isinstance(spec, RandomMap):
        return MapConstraints(full_rank=True)  # orthogonality: report-only
    if isinstance(spec, IdentityMap):
        return MapConstraints(orthogonal=True, full_rank=True)
    target = spec.cond_target
    if cond_ls is not None:
        target = projected_cond(target, cond_ls)
        return MapConstraints(
            full_rank=True,
            cond_min=target * (1.0 - SPECTRAL_REL_TOL),
            cond_max=target * (1.0 + SPECTRAL_REL_TOL),
        )
    return MapConstraints(full_rank=True, cond_max=target * (1.0 + SPECTRAL_REL_TOL))


def fit_extra_map(
    name: str,
    spec: ExtraMapSpec,
    train_loader: DataLoader,
    device: torch.device,
    A_ls: torch.Tensor | None = None,
    normalized: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, SpectralStats]:
    """Fit one configured extra map (cond starts from ``A_ls``)."""
    cond_ls = None
    match spec:
        case CondMap():
            A, b = train_affine_mapping_cond_bounded(
                train_loader=train_loader,
                cond_target=spec.cond_target,
                A_ls=A_ls,
                device=device,
                normalized=normalized,
            )
            if A_ls is not None:
                cond_ls = spectral_stats(A_ls).condition_number
        case RandomMap():
            if A_ls is None:
                raise ValueError(
                    f"extra map {name!r}: 'random' needs A_ls for its shape"
                )
            d_tgt, d_src = A_ls.shape
            gen = torch.Generator(device=A_ls.device).manual_seed(spec.seed)
            A = (
                torch.randn(d_tgt, d_src, generator=gen, device=A_ls.device)
                / d_src**0.5
            )
            b = torch.zeros(d_tgt, device=A_ls.device)
        case IdentityMap():
            if A_ls is None:
                raise ValueError(
                    f"extra map {name!r}: 'identity' needs A_ls for its shape"
                )
            d_tgt, d_src = A_ls.shape
            if d_tgt != d_src:
                raise ValueError(
                    f"extra map {name!r}: 'identity' needs d_src == d_tgt "
                    f"(got d_src={d_src}, d_tgt={d_tgt})"
                )
            A = torch.eye(d_tgt, device=A_ls.device)
            b = torch.zeros(d_tgt, device=A_ls.device)
    stats = validate_map(A, constraints_for_spec(spec, cond_ls), name=f"A_{name}")
    return A, b, stats


def fit_and_save_extra_maps(
    specs: ExtraMapSpecs,
    train_loader: DataLoader,
    paths: dict[str, Path],
    device: torch.device,
    A_ls: torch.Tensor | None = None,
    normalized: bool = False,
) -> dict[str, SpectralStats]:
    """Fit, validate and save every configured extra map of one run."""
    stats: dict[str, SpectralStats] = {}
    for name, spec in specs.items():
        A, b, s = fit_extra_map(
            name=name,
            spec=spec,
            train_loader=train_loader,
            device=device,
            A_ls=A_ls,
            normalized=normalized,
        )
        save_affine_mapping(A=A, b=b, filename=paths[f"A_{name}"])
        stats[name] = s
    return stats
