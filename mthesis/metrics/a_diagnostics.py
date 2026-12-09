from __future__ import annotations

from pathlib import Path

import h5py
import pandas as pd
import torch
import torch.nn.functional as F
from loguru import logger

from mthesis.config import Split
from mthesis.utils.loaders import load_affine_mapping, load_classifier


def load_split(
    h5_path: Path, layer_idx: int, split: Split, device: torch.device
) -> torch.Tensor:
    with h5py.File(h5_path, "r") as f:
        return (
            torch.from_numpy(f[f"{split}/layer_{layer_idx}"][:])  # type: ignore[index]
            .float()
            .to(device)
        )


def residual_metrics(
    X: torch.Tensor, Y: torch.Tensor, A: torch.Tensor, b: torch.Tensor
) -> dict[str, float]:
    with torch.no_grad():
        Y_hat = F.linear(X, A, b)
        per_sample_sq = ((Y - Y_hat) ** 2).sum(dim=1)
        per_sample_norm = per_sample_sq.sqrt()
        cos = F.cosine_similarity(Y_hat, Y, dim=1)
    return {
        "n_samples": int(X.shape[0]),
        "mean_residual_norm": per_sample_norm.mean().item(),
        "std_residual_norm": per_sample_norm.std(unbiased=False).item(),
        "max_residual_norm": per_sample_norm.max().item(),
        "mean_residual_sq": per_sample_sq.mean().item(),
        "rmse": per_sample_sq.mean().sqrt().item(),
        "mean_cosine_sim": cos.mean().item(),
    }


def diagnose_A(
    A_path: Path,
    src_h5_path: Path,
    tgt_h5_path: Path,
    src_layer_idx: int,
    tgt_layer_idx: int,
    save_path: Path | None = None,
    src_clf_path: Path | None = None,
    tgt_clf_path: Path | None = None,
    delta: float | None = None,
    cond_target: float | None = None,
    device: torch.device | None = None,
    decile_tie_tol: float | None = None,
    geo_rtol: float | None = None,
) -> pd.DataFrame:
    """Spectral, residual and concept-vector diagnostics of one affine map.

    With ``decile_tie_tol`` set, ``v_S_energy_frac_bottom_decile`` is NaN when
    the singular values at the decile edge differ by less than that fraction of
    the largest (e.g. an orthogonal A), where the bottom subspace is arbitrary.
    ``geo_rtol`` is the singular-value cutoff of the pseudo-inverse behind
    ``v_geo`` (default: torch's).
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    A, b, _mu_x, _mu_y = load_affine_mapping(filename=A_path, device=device)
    A, b = A.detach(), b.detach()
    d_tgt, d_src = int(A.shape[0]), int(A.shape[1])

    # ---- SVD / conditioning ----
    U, s, Vh = torch.linalg.svd(A, full_matrices=False)  # A ~= U @ diag(s) @ Vh
    sigma_min, sigma_max = float(s.min()), float(s.max())
    cond = sigma_max / sigma_min if sigma_min > 0 else float("inf")
    pinv_norm = 1.0 / sigma_min if sigma_min > 0 else float("inf")
    rank = int(torch.linalg.matrix_rank(A).item())

    # ---- Eigenvalues (square A only) ----
    if d_src == d_tgt:
        # On GPU eigvals overwrites an orthogonal input in place.
        eig_abs = torch.linalg.eigvals(A.clone()).abs()
        eig_abs_min, eig_abs_max = float(eig_abs.min()), float(eig_abs.max())
    else:
        eig_abs_min = eig_abs_max = float("nan")

    I_src = torch.eye(d_src, device=device)
    I_tgt = torch.eye(d_tgt, device=device)

    row: dict[str, object] = {
        "A_path": str(A_path),
        "d_src": d_src,
        "d_tgt": d_tgt,
        "rank": rank,
        "is_full_rank": rank == min(d_src, d_tgt),
        "sigma_min": sigma_min,
        "sigma_max": sigma_max,
        "eig_abs_min": eig_abs_min,
        "eig_abs_max": eig_abs_max,
        "condition_number": cond,
        "pinv_op_norm": pinv_norm,  # = ||A^+||_2 = 1/sigma_min
        "ATA_minus_I_fro": float(torch.linalg.norm(A.T @ A - I_src)),
        "AAT_minus_I_fro": float(torch.linalg.norm(A @ A.T - I_tgt)),
        "A_fro": float(torch.linalg.norm(A)),
        "b_norm": float(torch.linalg.norm(b)),
    }

    # ---- Per-split residuals ----
    for split in ("train", "val", "test"):
        try:
            X = load_split(src_h5_path, src_layer_idx, split, device)
            Y = load_split(tgt_h5_path, tgt_layer_idx, split, device)
        except (FileNotFoundError, KeyError) as e:
            logger.info(f"  [A-diag skip {split}] {e}")
            continue
        for k, v in residual_metrics(X, Y, A, b).items():
            row[f"{split}_{k}"] = v

    # ---- Classifier-dependent diagnostics ----
    if src_clf_path is not None and Path(src_clf_path).exists():
        clf = load_classifier(classifier_path=src_clf_path)
        v_S = torch.as_tensor(clf.coef_, dtype=A.dtype, device=device)  # (1, d_src)
        try:
            v_geo = v_S @ torch.linalg.pinv(A, rtol=geo_rtol)
            v_fwd = v_S @ A.T
            v_S_norm = float(torch.linalg.norm(v_S))
            v_fwd_norm = float(torch.linalg.norm(v_fwd))
            v_geo_norm = float(torch.linalg.norm(v_geo))
            row.update(
                {
                    "src_clf_path": str(src_clf_path),
                    "v_S_norm": v_S_norm,
                    "v_fwd_norm": v_fwd_norm,
                    "v_geo_norm": v_geo_norm,
                    "v_geo_over_v_fwd": v_geo_norm / v_fwd_norm
                    if v_fwd_norm > 0
                    else float("inf"),
                    "v_geo_norm_sq": v_geo_norm**2,
                }
            )

            # ---- v_S alignment with A's singular directions ----
            # c_i = coefficient of v_S along right-singular vector i; how much
            # of v_S's energy sits in directions A amplifies (large s_i) vs
            # attenuates/floors (small s_i) shapes v_fwd's signal-to-noise.
            c = v_S @ Vh.T  # (1, k), k = min(d_src, d_tgt)
            c_energy = (c**2).squeeze(0)  # (k,)
            total_energy = float(c_energy.sum())
            if total_energy > 0:
                n_dirs = s.shape[0]
                n_bottom = max(1, n_dirs // 10)
                order = torch.argsort(s)
                bottom_idx = order[:n_bottom]
                edge = s[order[min(n_bottom, n_dirs - 1)]] - s[order[n_bottom - 1]]
                tied = (
                    decile_tie_tol is not None
                    and n_bottom < n_dirs
                    and float(edge) <= decile_tie_tol * sigma_max
                )
                row.update(
                    {
                        "v_S_sigma_weighted_mean": float(
                            (c_energy * s).sum() / total_energy
                        ),
                        "v_S_energy_frac_bottom_decile": float("nan")
                        if tied
                        else float(c_energy[bottom_idx].sum() / total_energy),
                    }
                )

                v_T = None
                if tgt_clf_path is not None and Path(tgt_clf_path).exists():
                    tgt_clf = load_classifier(classifier_path=tgt_clf_path)
                    v_T = torch.as_tensor(tgt_clf.coef_, dtype=A.dtype, device=device)
                    row["v_fwd_cos_vT"] = float(F.cosine_similarity(v_fwd, v_T))

                floor_masks: dict[str, torch.Tensor] = {}
                if delta is not None:
                    floor_masks["delta"] = s < delta
                if cond_target is not None and sigma_max > 0:
                    floor_masks["condfloor"] = s < (sigma_max / cond_target)

                cs = c * s  # (1, k): coefficients of v_fwd in A's left-singular basis
                for name, mask in floor_masks.items():
                    if not mask.any():
                        row[f"v_S_energy_frac_below_{name}"] = 0.0
                        continue
                    row[f"v_S_energy_frac_below_{name}"] = float(
                        c_energy[mask].sum() / total_energy
                    )
                    if v_T is not None:
                        v_fwd_below = cs[:, mask] @ U[:, mask].T  # (1, d_tgt)
                        row[f"v_fwd_below_{name}_cos_vT"] = float(
                            F.cosine_similarity(v_fwd_below, v_T)
                        )
        except RuntimeError as e:
            logger.info(f"  [A-diag skip clf metrics] pinv failed: {e}")

    df = pd.DataFrame([row])
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
    return df


def aggregate_a_diagnostics(
    folder_dir: Path, all_rows: list[dict]
) -> pd.DataFrame | None:
    """Write ``aggregated_A_diagnostics.csv`` + a per (map_type, centered) summary."""
    if not all_rows:
        return None
    df = pd.DataFrame(all_rows)
    df.to_csv(folder_dir / "aggregated_A_diagnostics.csv", index=False)

    metric_cols = [
        c
        for c in df.columns
        if df[c].dtype.kind in ("f", "i") and c not in ("d_src", "d_tgt", "n_samples")
    ]
    summary = (
        df.groupby(["map_type", "centered"])[metric_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.to_csv(folder_dir / "aggregated_A_diagnostics_summary.csv", index=False)
    logger.info(f"Saved {folder_dir / 'aggregated_A_diagnostics.csv'}")
    return df
