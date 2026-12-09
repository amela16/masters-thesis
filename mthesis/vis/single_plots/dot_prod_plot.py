"""Single-metric plot: dot product of transferred concept vectors with the
target probe vectors (v_T, vmean_T).

Reads the table written by `mthesis/metrics/probe_comparison/dot_prod_table.py`
(columns vec1, vec2, dot_prod) and draws two panels -- non-orthogonal (ls) and
orthogonal (ortho) maps. Ported from the `_dotprod_row` helper of the thesis
metric overview; the multi-run mean/std version belongs in
`mthesis/vis/overview_plots/`.

Thin wrapper around `_plot_vector_alignment` in
`mthesis/vis/single_plots/cosine_sim_plot.py`, which holds the shared bar-plot
core; dot product only adds y-limit padding since (unlike cosine sim) it's
unbounded.
"""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from mthesis.vis.single_plots.cosine_sim_plot import _plot_vector_alignment


def plot_dot_prod(
    dot_df: pd.DataFrame | str | Path,
    save_path: Path | None = None,
    value_col: str = "dot_prod",
) -> Figure:
    """Bar plot of dot product vs v_T / vmean_T, one panel per map.

    Args:
        dot_df: DataFrame or path to the dot-product table.
        save_path: if given, the figure is written here (dirs created).
        value_col: column holding the value; falls back to "mean" if absent.
    """
    return _plot_vector_alignment(
        dot_df,
        value_col,
        ylabel="Dot Prod",
        label="dot product",
        save_path=save_path,
        pad_ylim=True,
        sharey=False,
    )
