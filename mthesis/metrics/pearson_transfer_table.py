from pathlib import Path

import pandas as pd
import torch
from loguru import logger

from mthesis.config import Split

PEARSON_CSV_COLUMNS = [
    "A_type",
    "experiment",
    "source_model",
    "target_model",
    "split",
    "run",
    "pearson_raw_mean",
    "pearson_raw_fisher_mean",
    "pearson_transferred_mean",
    "pearson_transferred_fisher_mean",
    "pearson_transferred_std",
    "pearson_transferred_median",
    "valid_dimensions",
    "excluded_dimensions",
]

# Composite key that identifies "the same row" across pipeline calls -- a
# later call for the same key replaces the earlier row (see
# append_pearson_rows); a different run keeps its own row.
PEARSON_CSV_KEY_COLUMNS = [
    "A_type",
    "experiment",
    "source_model",
    "target_model",
    "split",
    "run",
]

DEFAULT_PEARSON_CSV_PATH = Path("ckpts/pearson_correlations.csv")

# A dimension with variance at or below this (on either side) has an
# undefined Pearson r and is excluded from every stat.
DEFAULT_VAR_TOL = 1e-8

# Fisher-z transform is undefined at |r| == 1; clip just inside it.
DEFAULT_FISHER_EPS = 1e-6


def _per_dimension_pearson(
    X: torch.Tensor, Y: torch.Tensor, var_tol: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pearson r per column of `(N, D)`` ``X``/``Y``, computed over the sample axis.

    Pearson correlation coefficient for each column:
    r_j = cov(X_j, Y_j) / sqrt(var(X_j) * var(Y_j))

    Result is vector:
    [r_1, r_2, ..., r_D]
    """
    # Center Dimension
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)

    # Compute variance and covariance
    var_x = (Xc**2).mean(dim=0)
    var_y = (Yc**2).mean(dim=0)
    cov = (Xc * Yc).mean(dim=0)

    # exclude dimensions with zero variance, Pearson correlation undefined for constant variable
    valid_mask = (var_x > var_tol) & (var_y > var_tol)

    # compute Pearson correlation
    denom = torch.sqrt(var_x * var_y)
    r = torch.full_like(denom, float("nan"))
    r[valid_mask] = cov[valid_mask] / denom[valid_mask]
    return r, valid_mask


def _summarize(
    r: torch.Tensor, valid_mask: torch.Tensor, fisher_eps: float
) -> dict[str, float | int]:
    """Mean/Fisher-mean/std/median over the valid entries of a per-dimension r vector."""
    valid_r = r[valid_mask]
    n_valid = int(valid_mask.sum().item())
    n_excluded = int((~valid_mask).sum().item())
    if n_valid == 0:
        return {
            "mean": float("nan"),
            "fisher_mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "valid_dimensions": 0,
            "excluded_dimensions": n_excluded,
        }
    # mean
    mean = float(valid_r.mean().item())
    # standard deviation
    std = float(torch.sqrt(((valid_r - mean) ** 2).mean()).item())
    # median
    median = float(valid_r.median().item())
    # fisher-z averaged correlation
    clipped = valid_r.clamp(-1.0 + fisher_eps, 1.0 - fisher_eps)
    fisher_mean = float(torch.tanh(torch.atanh(clipped).mean()).item())
    return {
        "mean": mean,
        "fisher_mean": fisher_mean,
        "std": std,
        "median": median,
        "valid_dimensions": n_valid,
        "excluded_dimensions": n_excluded,
    }


def compute_pearson_transfer_row(
    A_type: str,
    experiment: str,
    source_model: str,
    target_model: str,
    split: Split,
    run: int | str,
    X_src: torch.Tensor,
    Y_src: torch.Tensor,
    A: torch.Tensor,
    b: torch.Tensor,
    var_tol: float = DEFAULT_VAR_TOL,
    fisher_eps: float = DEFAULT_FISHER_EPS,
) -> dict:
    """One CSV row: raw + post-transfer Pearson stats for one fitted map.

    ``X_src``/``Y_src`` must be row-aligned (same N examples, same order --
    only the row *count* is checked here, ordering is the caller's contract)
    held-out activations, i.e. **not** the rows ``A``/``b`` were fit on.
    ``run`` identifies which fit produced ``A``/``b`` (e.g. a seed/run index);
    pass a constant (e.g. ``0``) for pipelines with a single fixed model pair.
    """
    if X_src.shape[0] != Y_src.shape[0]:
        raise AssertionError(
            f"X_src and Y_src must have the same number of rows (same, "
            f"row-aligned examples): {X_src.shape[0]} vs {Y_src.shape[0]}"
        )
    if X_src.shape[1] != Y_src.shape[1]:
        raise AssertionError(
            "pearson_raw is an index-aligned baseline and requires matching "
            f"dimensionality: X_src has {X_src.shape[1]} dims, Y_src has "
            f"{Y_src.shape[1]}"
        )

    Transferred_X_src = X_src @ A.T + b
    if Transferred_X_src.shape != Y_src.shape:
        raise AssertionError(
            f"Transferred_X_src.shape {tuple(Transferred_X_src.shape)} != "
            f"Y_src.shape {tuple(Y_src.shape)}"
        )

    # before transfer
    raw_r, raw_mask = _per_dimension_pearson(X_src, Y_src, var_tol)
    raw_stats = _summarize(raw_r, raw_mask, fisher_eps)

    # after transfer
    trans_r, trans_mask = _per_dimension_pearson(Transferred_X_src, Y_src, var_tol)
    trans_stats = _summarize(trans_r, trans_mask, fisher_eps)

    return {
        "A_type": A_type,
        "experiment": experiment,
        "source_model": source_model,
        "target_model": target_model,
        "split": split,
        "run": run,
        "pearson_raw_mean": raw_stats["mean"],
        "pearson_raw_fisher_mean": raw_stats["fisher_mean"],
        "pearson_transferred_mean": trans_stats["mean"],
        "pearson_transferred_fisher_mean": trans_stats["fisher_mean"],
        "pearson_transferred_std": trans_stats["std"],
        "pearson_transferred_median": trans_stats["median"],
        "valid_dimensions": trans_stats["valid_dimensions"],
        "excluded_dimensions": trans_stats["excluded_dimensions"],
    }


def pearson_transfer_rows(
    experiment: str,
    source_model: str,
    target_model: str,
    split: Split,
    run: int | str,
    X_src: torch.Tensor,
    Y_src: torch.Tensor,
    maps: dict[str, tuple[torch.Tensor, torch.Tensor]],
    var_tol: float = DEFAULT_VAR_TOL,
    fisher_eps: float = DEFAULT_FISHER_EPS,
) -> list[dict]:
    """One row per ``maps`` entry (``{A_type: (A, b)}``), all scored against the
    same held-out, row-aligned ``(X_src, Y_src)`` pair.
    """
    return [
        compute_pearson_transfer_row(
            A_type=A_type,
            experiment=experiment,
            source_model=source_model,
            target_model=target_model,
            split=split,
            run=run,
            X_src=X_src,
            Y_src=Y_src,
            A=A,
            b=b,
            var_tol=var_tol,
            fisher_eps=fisher_eps,
        )
        for A_type, (A, b) in maps.items()
    ]


def append_pearson_rows(
    rows: list[dict], csv_path: Path = DEFAULT_PEARSON_CSV_PATH
) -> Path:
    """Upsert ``rows`` into the shared Pearson-correlation CSV.

    Keyed on :data:`PEARSON_CSV_KEY_COLUMNS`: a row whose key already exists
    in the file is replaced by the new one (re-running a stage refreshes its
    numbers instead of piling up stale duplicates); new keys are appended.
    The header is written once, on first creation.
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows, columns=PEARSON_CSV_COLUMNS)

    if csv_path.exists():
        existing_df = pd.read_csv(csv_path)
        new_keys = pd.MultiIndex.from_frame(new_df[PEARSON_CSV_KEY_COLUMNS])  # type: ignore
        existing_keys = pd.MultiIndex.from_frame(existing_df[PEARSON_CSV_KEY_COLUMNS])  # type: ignore
        keep = existing_df.loc[~existing_keys.isin(new_keys)]
        combined = pd.concat([keep, new_df], ignore_index=True)
    else:
        combined = new_df

    combined = combined[PEARSON_CSV_COLUMNS]
    combined.to_csv(csv_path, index=False)
    logger.info(f"Wrote {len(combined)} row(s) ({len(rows)} upserted) to {csv_path}")
    return csv_path
