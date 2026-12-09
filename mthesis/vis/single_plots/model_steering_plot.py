"""Single-metric plot: full-model steering sweep.

Consumes the sweep dict returned by
`mthesis/metrics/steering/model_steering.compute_model_steering`
(keys: "alphas", "baseline", "curves") and draws two panels -- non-orthogonal
(ls) and orthogonal (ortho) maps. Colours/linestyles follow the thesis metric
overview so a vector keeps the same look across figures.

Shares its plotting core (`plot_steering_curve`) with
`mthesis/vis/single_plots/probe_steering_plot.py` -- the two sweeps have the same
"fraction positive vs alpha" shape, differing only in title and data source.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from loguru import logger
from matplotlib.figure import Figure

# Per-concept colour, ignoring the _ls / _ortho / _specfloor map suffix.
CONCEPT_COLORS = {
    "v_T": "#4C72B0",  # blue
    "vmean_T": "#C44E52",  # red
    "v_fwd": "#4C72B0",  # blue
    "v_geo": "#DD8452",  # orange
    "vmean_fwd": "#55A868",  # green
    "vmean_geo": "#8172B3",  # purple
}

LINESTYLES = {
    "v_T": "solid",
    "vmean_T": "solid",
    "v_fwd_ls": "dashed",
    "v_geo_ls": "dotted",
    "vmean_fwd_ls": (0, (5, 2, 1, 2)),
    "vmean_geo_ls": (0, (3, 1, 1, 1, 1, 1)),
    "v_fwd_ortho": "dashed",
    "v_geo_ortho": "dotted",
    "vmean_fwd_ortho": (0, (5, 2, 1, 2)),
    "vmean_geo_ortho": (0, (3, 1, 1, 1, 1, 1)),
}

SUFFIX_TITLE = {"ls": "Non-ortho. A", "ortho": "Ortho. A"}


def concept_color(key: str) -> str | None:
    """Colour for a concept-vector key, ignoring any _ls/_ortho/_specfloor suffix."""
    for suffix in ("_ls", "_ortho", "_specfloor"):
        if key.endswith(suffix):
            key = key[: -len(suffix)]
            break
    return CONCEPT_COLORS.get(key)


def _group(curves: dict) -> dict:
    """Split concept vectors into the ls and ortho map groups (v_*_T in both)."""
    return {
        "ls": {k: v for k, v in curves.items() if ("ls" in k or "_T" in k)},
        "ortho": {k: v for k, v in curves.items() if ("ortho" in k or "_T" in k)},
    }


def plot_steering_curve(
    result: dict,
    save_path: Path | None = None,
    title: str = "Steering",
) -> Figure:
    """Plot the fraction of positive predictions vs steering magnitude alpha.

    Shared core for `plot_model_steering` and (via `probe_steering_plot.py`)
    `plot_probe_steering` -- both sweeps have this same shape.

    Args:
        result: output of `compute_model_steering`/`compute_probe_steering`
            with "alphas", "baseline", "curves" ({vec_name: [fraction
            positive per alpha]}).
        save_path: if given, the figure is written here (dirs created).
        title: figure/panel title prefix.
    """
    alphas = result["alphas"]
    baseline = result.get("baseline")
    groups = _group(result["curves"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    for ax, suffix in zip(axes, ["ls", "ortho"], strict=False):
        for name, curve in groups[suffix].items():
            ax.plot(
                alphas,
                curve,
                label=name,
                lw=1.3,
                linestyle=LINESTYLES.get(name, "solid"),
                color=concept_color(name),
            )
        if baseline is not None:
            ax.axhline(baseline, color="gray", ls="--", lw=0.8)
        ax.axvline(0, color="gray", ls=":", lw=0.8)
        ax.set_xlabel("Alpha", fontsize=9)
        ax.set_ylabel("Fraction predicted positive", fontsize=9)
        ax.set_title(f"{title} — {SUFFIX_TITLE[suffix]}", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved {title.lower()} plot to {save_path}")
    return fig


def plot_model_steering(
    result: dict,
    save_path: Path | None = None,
    title: str = "Model Steering",
) -> Figure:
    """Plot the fraction of positive model predictions vs steering alpha."""
    return plot_steering_curve(result, save_path=save_path, title=title)
