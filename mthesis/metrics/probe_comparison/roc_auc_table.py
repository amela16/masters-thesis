from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import auc, roc_curve

from mthesis.utils.loaders import (
    concept_vectors_to_tensors,
    gather_xy,
    load_affine_mapping,
)
from mthesis.utils.save import save_table


def compute_auc(
    y_true: torch.Tensor, X: torch.Tensor, v: torch.Tensor, b: torch.Tensor
) -> float:
    """y_true: [num_samples]
    X:  [num_samples, dim]
    v:  [1, dim]
    b : [1]
    """
    if X.shape[0] != y_true.shape[0] or b.shape[0] != v.shape[0]:
        raise ValueError("Compute ROC AUC Value, shape does not match ")
    # Rank on raw logits: AUC is invariant under monotone transforms, and
    # float32 sigmoid saturates to exactly 0/1 for |logit| > ~17, collapsing
    # unnormalized probes (e.g. diff-of-means) into ties.
    logits = X @ v.T + b
    y_score = logits.cpu().numpy()
    y_np = y_true.cpu().numpy()
    if len(np.unique(y_np)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_np, y_score)
    return auc(fpr, tpr)


def compute_roc_table(
    concept_vectors: dict,
    src_acts_loaders: dict,
    tgt_acts_loaders: dict,
    A_ortho_path: Path,
    A_ls_path: Path,
    device: torch.device = torch.device("cuda"),
    save_path: Path = Path("roc_auc_table.csv"),
    extra_map_paths: dict | None = None,
) -> pd.DataFrame:

    cv = concept_vectors_to_tensors(concept_vectors, device)
    A_ortho, bA_ortho, mu_x_ortho, mu_y_ortho = load_affine_mapping(
        filename=A_ortho_path, device=device
    )  # [d_T, d_S]
    A_ls, bA_ls, mu_x_ls, mu_y_ls = load_affine_mapping(
        filename=A_ls_path, device=device
    )  # [d_T, d_S]
    # Extra full-rank, non-orthogonal maps (e.g. the spectral-floor A). Each
    # gets the same rows the least-squares map gets, with the map name as the
    # key/label suffix. extra_map_paths=None -> original ortho/ls-only output.
    extra_maps = {
        name: load_affine_mapping(filename=path, device=device)[:2]
        for name, path in (extra_map_paths or {}).items()
    }

    records = []
    for split in ("train", "val", "test"):
        # X = [num_samples, dim], y = [num_samples]
        X_src, y_src = gather_xy(src_acts_loaders[split], device)
        X_tgt, y_tgt = gather_xy(tgt_acts_loaders[split], device)
        X_ortho = X_src @ A_ortho.T + bA_ortho
        X_ls = X_src @ A_ls.T + bA_ls

        evaluations = [
            ("v_S", y_src, X_src, "source data"),
            ("v_T", y_tgt, X_tgt, "target data"),
            ("vmean_S", y_src, X_src, "source data"),
            ("vmean_T", y_tgt, X_tgt, "target data"),
            ("v_T", y_src, X_ortho, "transferred source data (ortho)"),
            ("v_T", y_src, X_ls, "transferred source data (ls)"),
            ("vmean_T", y_src, X_ortho, "transferred source data (ortho)"),
            ("vmean_T", y_src, X_ls, "transferred source data (ls)"),
            ("v_fwd_ortho", y_tgt, X_tgt, "target data"),
            ("v_fwd_ls", y_tgt, X_tgt, "target data"),
            ("v_geo_ortho", y_tgt, X_tgt, "target data"),
            ("v_geo_ls", y_tgt, X_tgt, "target data"),
            ("v_fwd_ortho", y_src, X_ortho, "transferred source data"),
            ("v_fwd_ls", y_src, X_ls, "transferred source data"),
            ("v_geo_ortho", y_src, X_ortho, "transferred source data"),
            ("v_geo_ls", y_src, X_ls, "transferred source data"),
            ("vmean_fwd_ortho", y_tgt, X_tgt, "target data"),
            ("vmean_fwd_ls", y_tgt, X_tgt, "target data"),
            ("vmean_geo_ortho", y_tgt, X_tgt, "target data"),
            ("vmean_geo_ls", y_tgt, X_tgt, "target data"),
            ("vmean_fwd_ortho", y_src, X_ortho, "transferred source data"),
            ("vmean_fwd_ls", y_src, X_ls, "transferred source data"),
            ("vmean_geo_ortho", y_src, X_ortho, "transferred source data"),
            ("vmean_geo_ls", y_src, X_ls, "transferred source data"),
        ]

        for ename, (A_e, bA_e) in extra_maps.items():
            X_e = X_src @ A_e.T + bA_e
            evaluations += [
                ("v_T", y_src, X_e, f"transferred source data ({ename})"),
                ("vmean_T", y_src, X_e, f"transferred source data ({ename})"),
                (f"v_fwd_{ename}", y_tgt, X_tgt, "target data"),
                (f"v_geo_{ename}", y_tgt, X_tgt, "target data"),
                (f"v_fwd_{ename}", y_src, X_e, "transferred source data"),
                (f"v_geo_{ename}", y_src, X_e, "transferred source data"),
                (f"vmean_fwd_{ename}", y_tgt, X_tgt, "target data"),
                (f"vmean_geo_{ename}", y_tgt, X_tgt, "target data"),
                (f"vmean_fwd_{ename}", y_src, X_e, "transferred source data"),
                (f"vmean_geo_{ename}", y_src, X_e, "transferred source data"),
            ]

        for name, y, X, data_label in evaluations:
            v, b = cv[name]
            if X.dtype != v.dtype:
                raise ValueError(
                    f"v is of type {v.dtype} and X is of type {X.dtype}. We want both to be of type torch.float32"
                )
            records.append(
                {
                    "split": split,
                    "classifier": name,
                    "data": data_label,
                    "roc_auc": compute_auc(y, X, v, b),
                }
            )

    df = pd.DataFrame(records, columns=["split", "classifier", "data", "roc_auc"])  # type: ignore
    save_table(df, save_path, "ROC-AUC table")
    return df
