"""Single-metric plot: probe (linear-classifier) steering sweep.

Consumes the sweep dict returned by
`mthesis/metrics/steering/probe_steering.compute_probe_steering`
(keys: "alphas", "baseline", "curves") and draws two panels -- non-orthogonal
(ls) and orthogonal (ortho) maps. Colours/linestyles follow the thesis metric
overview so a vector keeps the same look across figures.

Thin wrapper around `plot_steering_curve` in
`mthesis/vis/single_plots/model_steering_plot.py`, which holds the shared
plotting core.
"""

from pathlib import Path

from matplotlib.figure import Figure

from mthesis.vis.single_plots.model_steering_plot import plot_steering_curve


def plot_probe_steering(
    result: dict,
    save_path: Path | None = None,
    title: str = "Probe Steering",
) -> Figure:
    """Plot the fraction of positive probe predictions vs steering magnitude alpha.

    Args:
        result: output of `compute_probe_steering` with "alphas", "baseline",
            "curves" ({vec_name: [fraction positive per alpha]}).
        save_path: if given, the figure is written here (dirs created).
        title: figure/panel title prefix.
    """
    return plot_steering_curve(result, save_path=save_path, title=title)
