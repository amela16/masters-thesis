"""Single-metric plot: ROC-AUC of each probe on target vs transferred data.

Reads the table written by `mthesis/metrics/probe_comparison/roc_auc_table.py`
(columns split, classifier, data, roc_auc) and draws, for one split, two panels
-- non-orthogonal (ls) and orthogonal (ortho) maps. Ported from the
`_roc_auc_row` helper of the thesis metric overview; the multi-run mean/std
version belongs in `mthesis/vis/overview_plots/`.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from mthesis.config import Split

COL_SOURCE = "#F5C542"  # yellow
COL_TARGET = "#4C72B0"  # blue
COL_TRANSFER = "#FF8C00"  # orange

VECS = ["v_S", "vmean_S", "v_T", "vmean_T", "v_fwd", "v_geo", "vmean_fwd", "vmean_geo"]
SUFFIX_TITLE = {"ls": "Non-ortho. A", "ortho": "Ortho. A"}
_TRANSFER_LABEL = {
    "ls": "transferred source data (non-ortho)",
    "ortho": "transferred source data (ortho)",
}


def _val(rows: pd.DataFrame, value_col: str) -> float | None:
    return None if rows.empty else float(rows[value_col].to_numpy()[0])


def _draw_panel(ax: Axes, sub: pd.DataFrame, suffix: str, value_col: str) -> None:
    w = 0.28
    ax.set_xlim(-0.5, len(VECS) - 0.5)

    for i, vec in enumerate(VECS):
        if vec in ("v_S", "vmean_S"):
            v = _val(
                sub[(sub["classifier"] == vec) & (sub["data"] == "source data")],  # type: ignore
                value_col,
            )
            if v is not None:
                ax.bar(i, v, w, color=COL_SOURCE, label="source data")

        elif vec in ("v_T", "vmean_T"):
            key = _TRANSFER_LABEL[suffix]
            v_tgt = _val(
                sub[(sub["classifier"] == vec) & (sub["data"] == "target data")],  # type: ignore
                value_col,
            )
            v_tr = _val(
                sub[(sub["classifier"] == vec) & (sub["data"] == key)],  # type: ignore
                value_col,
            )
            if v_tgt is not None:
                ax.bar(i - w / 2, v_tgt, w, color=COL_TARGET, label="target data")
            if v_tr is not None:
                ax.bar(
                    i + w / 2,
                    v_tr,
                    w,
                    color=COL_TRANSFER,
                    label="transferred source data",
                )

        else:
            clf = f"{vec}_{suffix}"
            v_tgt = _val(
                sub[(sub["classifier"] == clf) & (sub["data"] == "target data")],  # type:ignore
                value_col,
            )
            v_tr = _val(
                sub[  # type:ignore
                    (sub["classifier"] == clf)
                    & (sub["data"] == "transferred source data")
                ],
                value_col,
            )
            if v_tgt is not None:
                ax.bar(i - w / 2, v_tgt, w, color=COL_TARGET)
            if v_tr is not None:
                ax.bar(i + w / 2, v_tr, w, color=COL_TRANSFER)

    ax.set_xticks(np.arange(len(VECS)))
    ax.set_xticklabels(VECS, fontsize=7, rotation=30, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_ylabel("ROC-AUC", fontsize=8)
    ax.axhline(0.5, color="grey", lw=0.7, ls="--")

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles, strict=False))
    ax.legend(by_label.values(), by_label.keys(), fontsize=6, loc="upper right")


def plot_roc_auc(
    roc_df: pd.DataFrame | str | Path,
    split: Split = "test",
    save_path: Path | None = None,
    value_col: str = "roc_auc",
) -> Figure:
    """ROC-AUC bar plot for one split, one panel per map (ls / ortho).

    Args:
        roc_df: DataFrame or path to the ROC-AUC table.
        split: which split to plot ("train" / "val" / "test").
        save_path: if given, the figure is written here (dirs created).
        value_col: column holding the value; falls back to "mean" if absent.
    """
    if isinstance(roc_df, (str, Path)):
        roc_df = pd.read_csv(roc_df)
    if value_col not in roc_df.columns and "mean" in roc_df.columns:
        value_col = "mean"

    sub = roc_df[roc_df["split"] == split]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, layout="constrained")
    for ax, suffix in zip(axes, ["ls", "ortho"], strict=False):
        _draw_panel(ax, sub, suffix, value_col)  # type: ignore
        ax.set_title(SUFFIX_TITLE[suffix], fontsize=10)
    fig.suptitle(f"ROC-AUC — split: {split}", fontsize=12, fontweight="bold")

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved ROC-AUC plot to {save_path}")
    return fig
