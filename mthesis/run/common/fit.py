"""Probe and affine-map fitting shared by the MLP and ResNet CAV stages."""

from pathlib import Path

import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader

from mthesis.config import Split
from mthesis.metrics.pearson_transfer_table import pearson_transfer_rows
from mthesis.models.affine_mappings.fit_extra_maps import (
    LS_CONSTRAINTS,
    ORTHO_CONSTRAINTS,
    fit_and_save_extra_maps,
)
from mthesis.models.affine_mappings.map_validation import spectral_stats, validate_map
from mthesis.models.affine_mappings.specs import ExtraMapSpecs
from mthesis.models.affine_mappings.train_ortho_mapping import (
    train_orthogonal_affine_mapping,
)
from mthesis.models.affine_mappings.train_ridge_regression_mapping import (
    train_affine_mapping_with_ridge,
)
from mthesis.models.probes.diff_means_probes import train_diff_means_probe
from mthesis.models.probes.logistic_probes import train_classifier
from mthesis.utils.loaders import gather_xy, load_affine_mapping
from mthesis.utils.save import save_affine_mapping, save_classifier


def fit_and_save_probes(
    X_train: np.ndarray,
    y_train: np.ndarray,
    clf_path: Path,
    vmean_path: Path,
    center: np.ndarray | None = None,
) -> None:
    """Fit and save the logistic (CAV) probe and the diff-of-means probe."""
    clf = train_classifier(X_train=X_train, y_train=y_train, with_bias=True)
    if center is not None:
        # Fitted on centered rows; shift the intercept so the probe applies to raw ones.
        clf.intercept_ = clf.intercept_ - clf.coef_ @ center.reshape(-1)
    save_classifier(classifier=clf, output_dir=clf_path.parent, filename=clf_path.name)

    v, b = train_diff_means_probe(X_train, y_train)
    np.savez(vmean_path, v=v, b=b)
    logger.info(f"Saved diff-of-means probe to {vmean_path}")


def fit_and_save_affine_maps(
    train_loader: DataLoader,
    eval_loader: DataLoader,
    map_paths: dict[str, Path],
    extra_map_specs: ExtraMapSpecs,
    device: torch.device,
    normalized: bool,
    experiment: str,
    source_model: str,
    target_model: str,
    eval_split: Split,
    run: int,
) -> list[dict]:
    """Fit, validate and save A_ls, A_ortho and the configured extra maps; return their Pearson rows.

    ``map_paths`` holds ``A_ls``, ``A_ortho`` and one ``A_<name>`` per extra map. The
    Pearson rows score every map on ``eval_loader``, rows held out from the fit.
    """
    # Non-orthogonal A (need not be full rank)
    A_ls, b_ls = train_affine_mapping_with_ridge(
        train_loader=train_loader, normalized=normalized
    )
    validate_map(A_ls, LS_CONSTRAINTS, name="A_ls")
    save_affine_mapping(A=A_ls, b=b_ls, filename=map_paths["A_ls"])

    # Orthogonal A (only possible when d_src == d_tgt)
    A_ortho, b_ortho = train_orthogonal_affine_mapping(
        train_loader=train_loader, normalized=normalized
    )
    validate_map(A_ortho, ORTHO_CONSTRAINTS, name="A_ortho")
    save_affine_mapping(A=A_ortho, b=b_ortho, filename=map_paths["A_ortho"])

    stats = spectral_stats(A_ls)
    logger.info(
        f"[A_ls] sigma=[{stats.sigma_min:.4g}, {stats.sigma_max:.4g}], "
        f"rank {stats.rank}/{min(stats.d_src, stats.d_tgt)}, "
        f"cond {stats.condition_number:.4g}"
    )
    fit_and_save_extra_maps(
        specs=extra_map_specs,
        train_loader=train_loader,
        paths=map_paths,
        device=device,
        A_ls=A_ls,
        normalized=normalized,
    )

    X_src, Y_src = gather_xy(eval_loader, device)
    maps = {"ls": (A_ls, b_ls), "ortho": (A_ortho, b_ortho)}
    for name in extra_map_specs:
        A, b, *_ = load_affine_mapping(filename=map_paths[f"A_{name}"], device=device)
        maps[name] = (A, b)
    return pearson_transfer_rows(
        experiment=experiment,
        source_model=source_model,
        target_model=target_model,
        split=eval_split,
        run=run,
        X_src=X_src,
        Y_src=Y_src,
        maps=maps,
    )
