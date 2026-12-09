"""Single-metric plot: model accuracy (source / stitched / target).

Reads the table written by `mthesis/metrics/probe_comparison/acc_table.py`
(columns model, split, acc) and draws one bar per model for a chosen split.
Ported from the `_acc_models_row` helper of the thesis metric overview; the
multi-run mean/std version belongs in `mthesis/vis/overview_plots/`.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.figure import Figure

from mthesis.config import Split

COL_SOURCE = "#F5C542"  # yellow
COL_TARGET = "#4C72B0"  # blue
COL_STITCH = "#FF8C00"  # orange


def _model_color(model_name: str) -> str:
    name = model_name.lower()
    if "source" in name:
        return COL_SOURCE
    if "target" in name:
        return COL_TARGET
    return COL_STITCH  # stitched / anything else


def plot_model_accuracy(
    acc_df: pd.DataFrame | str | Path,
    split: Split = "test",
    save_path: Path | None = None,
    value_col: str = "acc",
) -> Figure:
    """Bar plot of accuracy per model for one split.

    Args:
        acc_df: DataFrame or path to the accuracy table.
        split: which split to plot (table labels match case-insensitively).
        save_path: if given, the figure is written here (dirs created).
        value_col: column holding the value; falls back to "mean" if absent.
    """
    if isinstance(acc_df, (str, Path)):
        acc_df = pd.read_csv(acc_df)
    if value_col not in acc_df.columns and "mean" in acc_df.columns:
        value_col = "mean"

    sub = acc_df[acc_df["split"].str.lower() == split]
    models = list(sub["model"])
    values = [float(v) for v in sub[value_col]]
    colors = [_model_color(m) for m in models]

    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(models)), 4), layout="constrained")
    ax.bar(x, values, 0.6, color=colors)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8, rotation=20, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_ylabel("Accuracy", fontsize=9)
    ax.set_title(f"Model Accuracy — split: {split}", fontsize=11, fontweight="bold")
    ax.axhline(1.0, color="grey", lw=0.7, ls="--")

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved accuracy plot to {save_path}")
    return fig
