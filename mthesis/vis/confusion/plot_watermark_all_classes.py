"""Does the watermark shift ResNet predictions towards garbage truck more than towards any other of the 1000 classes?

Rows are vision models, columns source and target. Every panel draws delta p_j(s)
of all 1000 classes against the watermark scale in grey, garbage truck in red,
labels the classes that gain the most at the largest scale, and gives garbage
truck's rank among all classes per scale in the title.

    RESNET_PREPROCESSING=tv uv run python -m mthesis.vis.confusion.plot_watermark_all_classes

Reads class_shift.csv from mthesis/run/resnet/run_watermark_all_classes.py.
"""

import argparse
from pathlib import Path
from typing import Literal, get_args

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.axes import Axes

from mthesis.models.vision_models.resnet import GARBAGE_TRUCK_IDX
from mthesis.run.resnet.run_watermark_all_classes import MODEL_KEYS, sweep_dir
from mthesis.vis.confusion.plot_delta_prediction_frequency import (
    format_architecture,
    format_model_name,
)

Metric = Literal["freq", "prob"]
YLABELS: dict[Metric, str] = {
    "freq": r"$\Delta p_j(s) = p_j^{wm}(s) - p_j^{clean}$",
    "prob": r"$\Delta \bar{q}_j(s) = \bar{q}_j^{wm}(s) - \bar{q}_j^{clean}$",
}
DEFAULT_VISION_MODELS = ["resnet18", "resnet34", "resnet50"]
GARBAGE_COLOR = "#d62728"


def load_shift(base_dir: Path, vision_model: str) -> pd.DataFrame:
    path = base_dir / vision_model / "class_shift.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}.\nRun the sweep first:\n  sbatch "
            "apptainer/resnet/watermark_all_classes.slurm"
        )
    return pd.read_csv(path)


def garbage_ranks(deltas: pd.DataFrame) -> pd.Series:
    """Per scale (column): rank of garbage truck among all classes by delta, 1 = largest gain."""
    return (deltas > deltas.loc[GARBAGE_TRUCK_IDX]).sum() + 1


def spread(values: list[float], gap: float) -> list[float]:
    """Push sorted label positions at least ``gap`` apart, keeping their order."""
    order = np.argsort(values)[::-1]
    placed: list[float] = []
    for value in np.asarray(values)[order]:
        placed.append(min(value, placed[-1] - gap) if placed else value)
    out = np.empty(len(values))
    out[order] = placed
    return out.tolist()


def plot_panel(
    ax: Axes, shift: pd.DataFrame, metric: Metric, top: int, gap: float
) -> pd.Series:
    """Every class's delta against the scale; returns garbage truck's rank per scale."""
    deltas = shift.pivot(index="class_index", columns="scale", values=f"delta_{metric}")
    names = shift.drop_duplicates("class_index").set_index("class_index")["class_name"]
    scales = deltas.columns.to_numpy()
    ax.plot(scales, deltas.T.to_numpy(), color="0.75", lw=0.5, alpha=0.6, zorder=1)

    last = deltas[scales[-1]].drop(GARBAGE_TRUCK_IDX).nlargest(top)
    for index in last.index:
        ax.plot(scales, deltas.loc[index], color="0.35", lw=1.2, zorder=2)
    ax.plot(
        scales,
        deltas.loc[GARBAGE_TRUCK_IDX],
        color=GARBAGE_COLOR,
        lw=2.2,
        marker="o",
        ms=6,
        zorder=3,
    )

    labelled = [GARBAGE_TRUCK_IDX, *last.index]
    ys = spread(deltas.loc[labelled, scales[-1]].tolist(), gap)
    x_text = scales[-1] + 0.04 * np.ptp(scales)
    for index, y in zip(labelled, ys, strict=True):
        ax.annotate(names[index], (x_text, y), va="center", fontsize=8)
    ax.axhline(0.0, color="black", lw=1, alpha=0.4)
    ax.set_xticks(scales)
    ax.set_xlim(scales[0] - 0.05 * np.ptp(scales), scales[-1] + 0.45 * np.ptp(scales))
    ax.spines[["top", "right"]].set_visible(False)
    return garbage_ranks(deltas)


def plot_watermark_all_classes(
    vision_models: list[str], metric: Metric, top: int, base_dir: Path
) -> Path:
    """One row per vision model, one column per source/target model."""
    shifts = [load_shift(base_dir, vm) for vm in vision_models]
    column = f"delta_{metric}"
    limit = 1.15 * max(s[column].abs().max() for s in shifts)
    fig, axes = plt.subplots(
        len(vision_models),
        len(MODEL_KEYS),
        figsize=(12, 4.2 * len(vision_models)),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for row, shift in zip(axes, shifts, strict=True):
        for ax, key in zip(row, MODEL_KEYS, strict=True):
            part = shift[shift["model"] == key]
            ranks = plot_panel(ax, part, metric, top, gap=0.07 * limit)
            rank_text = ", ".join(str(r) for r in ranks)
            ax.set_title(
                f"{key.capitalize()} model ({format_model_name(part['model_name'].iloc[0])})\n"
                f"garbage truck rank of 1000 per scale: {rank_text}",
                fontsize=10,
            )
            ax.set_ylim(-limit, limit)
        arch = format_architecture(shift["model_name"].iloc[0].partition(".")[0])
        row[0].set_ylabel(f"{arch}\n{YLABELS[metric]}")
    for ax in axes[-1]:
        ax.set_xlabel("Watermark strength $s$")
    fig.suptitle(
        "Change in prediction over all 1000 ImageNet classes vs. watermark strength"
        if metric == "freq"
        else "Change in mean softmax over all 1000 ImageNet classes vs. watermark strength"
    )
    path = base_dir / f"delta_{metric}_all_classes.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "vision_models",
        nargs="*",
        default=DEFAULT_VISION_MODELS,
        help="Sweep folders to plot, one row each (default: %(default)s).",
    )
    parser.add_argument(
        "--metric",
        choices=get_args(Metric),
        default="freq",
        help="freq: share of argmax predictions; prob: mean softmax (default: %(default)s).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=3,
        help="Other classes to label, by gain at the largest scale (default: %(default)s).",
    )
    args = parser.parse_args()
    plot_watermark_all_classes(args.vision_models, args.metric, args.top, sweep_dir())


if __name__ == "__main__":
    main()
