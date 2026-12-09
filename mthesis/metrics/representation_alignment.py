from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from jaxtyping import Float
from loguru import logger
from torch.utils.data import DataLoader

from mthesis.utils.loaders import gather_xy, load_affine_mapping
from mthesis.utils.save import save_table


def _mean_cos_sim(
    X: Float[torch.Tensor, "n d"], Y: Float[torch.Tensor, "n d"]
) -> float:
    return F.cosine_similarity(X, Y, dim=1).mean().item()


def _linear_cka(
    X: Float[torch.Tensor, "n d_x"], Y: Float[torch.Tensor, "n d_y"]
) -> float:
    """Centered Kernel Alignment: ||Xc^T Yc||_F^2 / (||Xc^T Xc||_F ||Yc^T Yc||_F)."""
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    hsic = (Xc.T @ Yc).norm(p="fro") ** 2
    norm_x = (Xc.T @ Xc).norm(p="fro")
    norm_y = (Yc.T @ Yc).norm(p="fro")
    return (hsic / (norm_x * norm_y)).item()


def _mean_shift(
    X: Float[torch.Tensor, "_n d"], Y: Float[torch.Tensor, "_m d"]
) -> float:
    return (X.mean(dim=0) - Y.mean(dim=0)).norm(p=2).item()


def _covariance_diff(
    X: Float[torch.Tensor, "_n d"], Y: Float[torch.Tensor, "_m d"]
) -> float:
    cov_x = torch.cov(X.T)
    cov_y = torch.cov(Y.T)
    return (cov_x - cov_y).norm(p="fro").item()


def _cka_recovery(delta_cka: float, cka_xy: float) -> float:
    denom = 1 - cka_xy
    if abs(denom) < 1e-8:
        return float("nan")
    return delta_cka / denom


def compute_representation_alignment_table(
    architecture_type: str,
    src_acts_loaders: dict[str, DataLoader],
    tgt_acts_loaders: dict[str, DataLoader],
    A_ortho_path: Path,
    A_ls_path: Path,
    save_path: Path,
    device: torch.device,
    extra_map_paths: dict[str, Path] | None = None,
) -> pd.DataFrame:
    transforms = [
        ("ortho", A_ortho_path),
        ("ls", A_ls_path),
        *(extra_map_paths or {}).items(),
    ]

    rows: list[dict] = []
    for split in ("train", "val", "test"):
        if split not in src_acts_loaders or split not in tgt_acts_loaders:
            continue
        X, _ = gather_xy(src_acts_loaders[split], device)
        Y, _ = gather_xy(tgt_acts_loaders[split], device)
        n = min(len(X), len(Y))
        X, Y = X[:n].float(), Y[:n].float()

        if X.shape[1] != Y.shape[1]:
            logger.info(
                f"[representation_alignment] split={split!r}: source dim "
                f"{X.shape[1]} != target dim {Y.shape[1]}; skipping (Cos(X,Y)/"
                "Mean Shift/Covariance Diff need matching dims)."
            )
            continue

        cos_xy = _mean_cos_sim(X, Y)
        cka_xy = _linear_cka(X, Y)
        mean_shift = _mean_shift(X, Y)
        cov_diff = _covariance_diff(X, Y)

        for map_name, A_path in transforms:
            A, bA, _, _ = load_affine_mapping(filename=A_path, device=device)
            Y_hat = X @ A.T + bA

            cos_yhaty = _mean_cos_sim(Y_hat, Y)
            cka_yhaty = _linear_cka(Y_hat, Y)
            delta_cos = cos_yhaty - cos_xy
            delta_cka = cka_yhaty - cka_xy

            rows.append(
                {
                    "ArchitectureType": architecture_type,
                    "MapType": map_name,
                    "Split": split,
                    "Cos(X,Y)": cos_xy,
                    "Cos(Y_hat,Y)": cos_yhaty,
                    "delta cos": delta_cos,
                    "CKA(X,Y)": cka_xy,
                    "delta CKA": delta_cka,
                    "CKA_recovery": _cka_recovery(delta_cka, cka_xy),
                    "Mean Shift": mean_shift,
                    "Mean Shift Transferred": _mean_shift(Y_hat, Y),
                    "Covariance Diff": cov_diff,
                    "Covariance Diff Transferred": _covariance_diff(Y_hat, Y),
                }
            )

    df = pd.DataFrame(
        rows,
        columns=[
            "ArchitectureType",
            "MapType",
            "Split",
            "Cos(X,Y)",
            "Cos(Y_hat,Y)",
            "delta cos",
            "CKA(X,Y)",
            "delta CKA",
            "CKA_recovery",
            "Mean Shift",
            "Mean Shift Transferred",
            "Covariance Diff",
            "Covariance Diff Transferred",
        ],
    )
    save_table(df, save_path, "representation alignment table")
    return df
