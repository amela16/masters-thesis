"""Single-metric plot: cosine similarity of transferred concept vectors against
the target probe vectors (v_T, vmean_T).

Reads the table written by `mthesis/metrics/probe_comparison/cosine_sim_table.py`
(columns vec1, vec2, cosine_sim) and draws two panels -- non-orthogonal (ls)
and orthogonal (ortho) maps. Ported from the `_cosim_row` helper of the thesis
metric overview; the multi-run mean/std version belongs in
`mthesis/vis/overview_plots/`.

Shares its bar-plot core (`_plot_vector_alignment`) with
`mthesis/vis/single_plots/dot_prod_plot.py` -- both read a vec1/vec2-keyed table
and draw the same v_T/vmean_T grouped-bar layout.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.figure import Figure

from mthesis.vis.lookup_utils import lookup_value

COL_TARGET = "#4C72B0"  # blue -> vs v_T
COL_VMEAN = "#C44E52"  # red  -> vs vmean_T

PAIRS_BY_SUFFIX = {
    "ls": ["v_fwd_ls", "vmean_fwd_ls", "v_geo_ls", "vmean_geo_ls"],
    "ortho": ["v_fwd_ortho", "vmean_fwd_ortho", "v_geo_ortho", "vmean_geo_ortho"],
}
XLABELS = ["v_fwd", "vmean_fwd", "v_geo", "vmean_geo"]
SUFFIX_TITLE = {"ls": "Non-ortho. A", "ortho": "Ortho. A"}


def _plot_vector_alignment(
    df: pd.DataFrame | str | Path,
    value_col: str,
    ylabel: str,
    label: str,
    save_path: Path | None = None,
    pad_ylim: bool = False,
    sharey: bool = True,
) -> Figure:
    """Grouped bar plot of a vec1/vec2-keyed metric vs v_T / vmean_T, one panel per map.

    Args:
        df: DataFrame or path to the metric table.
        value_col: column holding the value; falls back to "mean" if absent
            (so an aggregated table still renders).
        ylabel: y-axis label.
        label: used in the "Saved {label} plot to ..." message.
        save_path: if given, the figure is written here (dirs created).
        pad_ylim: pad the y-limits around the data (for unbounded metrics
            like dot product; cosine sim is already bounded to [-1, 1]).
        sharey: share the y-axis between the two panels.
    """
    if isinstance(df, (str, Path)):
        df = pd.read_csv(df)
    if value_col not in df.columns and "mean" in df.columns:
        value_col = "mean"

    x = np.arange(len(XLABELS))
    w = 0.4
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=sharey, layout="constrained")
    for ax, suffix in zip(axes, ["ls", "ortho"], strict=False):
        pairs = PAIRS_BY_SUFFIX[suffix]
        vT = [lookup_value(df, "v_T", p, value_col) for p in pairs]
        vmT = [lookup_value(df, "vmean_T", p, value_col) for p in pairs]

        ax.bar(x - w / 2, vT, w, color=COL_TARGET, label="vs v_T")
        ax.bar(x + w / 2, vmT, w, color=COL_VMEAN, label="vs vmean_T")

        ax.set_xticks(x)
        ax.set_xticklabels(XLABELS, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(SUFFIX_TITLE[suffix], fontsize=10)

        if pad_ylim:
            all_vals = np.array(vT + vmT)
            y_min, y_max = all_vals.min(), all_vals.max()
            y_range = (y_max - y_min) or 1.0
            pad = y_range * 0.1
            ax.set_ylim(y_min - pad, y_max + pad)

        ax.axhline(0, color="grey", lw=0.7, ls="--")
        ax.legend(fontsize=7, loc="best")

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved {label} plot to {save_path}")
    return fig


def plot_cosine_sim(
    cosim_df: pd.DataFrame | str | Path,
    save_path: Path | None = None,
    value_col: str = "cosine_sim",
) -> Figure:
    """Bar plot of cosine similarity vs v_T / vmean_T, one panel per map.

    Args:
        cosim_df: DataFrame or path to the cosine-sim table.
        save_path: if given, the figure is written here (dirs created).
        value_col: column holding the value; falls back to "mean" if absent
            (so an aggregated table still renders).
    """
    return _plot_vector_alignment(
        cosim_df,
        value_col,
        ylabel="Cosine Sim",
        label="cosine similarity",
        save_path=save_path,
        pad_ylim=False,
        sharey=True,
    )
