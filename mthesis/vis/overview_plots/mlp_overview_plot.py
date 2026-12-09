"""MLP metric-overview figure (multi-run mean +/- std).

Ported from the thesis `src/vis/plot_merics_overview.py`. This is the aggregated
counterpart of the per-run plots in `mthesis/vis/single_plots/`: it reads the
`aggregated_*.csv` tables (columns include `mean` / `std`) and the per-run
steering `.npz` files, and lays every metric out as a 6-row x 2-col grid
(non-orthogonal `ls` | orthogonal `ortho` map).

This module also owns the shared row builders, colours and linestyles reused by
`resnet_overview_plot.py`.

NOTE: the `aggregated_*.csv` / `*.npz` inputs come from a per-run aggregation
step (thesis `evaluate_runs`) that is not yet ported into mthesis; until it is,
call these functions on directories that already contain those files.
"""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

from mthesis.config import Split
from mthesis.vis.lookup_utils import lookup_mean_std

type Npz = dict[str, list[npt.NDArray[np.float64]]]
type LineStyle = str | tuple[float, tuple[float, ...]]

# -- colours -----------------------------------------------------------------
COL_SOURCE = "#F5C542"  # yellow
COL_TARGET = "#4C72B0"  # blue
COL_TRANSFER = "#FF8C00"  # orange
COL_COSIM = "#5A9E6F"  # green


# Per-concept-vector colours, shared across every row of the overview figures so
# a given vector keeps the same colour throughout. v_T and v_fwd are both blue
# on purpose (they are told apart by linestyle, see LINESTYLES); the map suffix
# (_ls / _ortho / any extra-map name) is ignored when choosing a colour.
CONCEPT_COLORS = {
    "v_T": "#4C72B0",  # blue
    "vmean_T": "#C44E52",  # red
    "v_fwd": "#4C72B0",  # blue
    "v_geo": "#DD8452",  # orange
    "vmean_fwd": "#55A868",  # green
    "vmean_geo": "#8172B3",  # purple
}


def concept_color(key: str) -> str | None:
    """Colour for a concept-vector key, ignoring the map suffix (_ls, _ortho,
    any extra-map name).
    """
    for prefix in ("v_fwd", "v_geo", "vmean_fwd", "vmean_geo"):
        if key == prefix or key.startswith(prefix + "_"):
            return CONCEPT_COLORS.get(prefix)
    return CONCEPT_COLORS.get(key)


# Linestyle per transferred-vector family (any map suffix); solid otherwise.
_FAMILY_LINESTYLES: dict[str, LineStyle] = {
    "v_fwd": "dashed",
    "v_geo": "dotted",
    "vmean_fwd": (0, (5, 2, 1, 2)),
    "vmean_geo": (0, (3, 1, 1, 1, 1, 1)),
}


def concept_linestyle(key: str) -> LineStyle:
    """Linestyle for a concept-vector key, ignoring the map suffix."""
    for prefix, style in _FAMILY_LINESTYLES.items():
        if key == prefix or key.startswith(prefix + "_"):
            return style
    return LINESTYLES.get(key, "solid")


MAPPING_KEYS = {
    "Non-ortho. A": "ls",
    "Ortho. A": "ortho",
}

SPLIT_MAP = {"train": "Train", "val": "Val", "test": "Test"}

LINESTYLES: dict[str, LineStyle] = {
    "v_T": "solid",
    "v_S": "solid",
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

# The ROC-AUC "transferred source data" label written by compute_roc_table for
# v_T / vmean_T, keyed by map suffix. Any other suffix falls back to the
# generic "transferred source data (<suffix>)" label.
_TRANSFER_LABEL = {
    "ls": "transferred source data (non-ortho)",
    "ortho": "transferred source data (ortho)",
}


def _acc_models_row(
    axes: Sequence[Axes],
    acc_df: pd.DataFrame | str | Path,
    split: Split,
    suffixes: tuple[str, ...] = ("ls", "ortho"),
) -> None:
    """Row 0 - Model Accuracy.
    One column per map suffix: Source | Stitched <map> | Target.
    """
    if isinstance(acc_df, (str, Path)):
        acc_df = pd.read_csv(acc_df)

    sub = acc_df[acc_df["split"].str.lower() == split.lower()]

    # (label, df_model_name, color) groups per map suffix.
    _STITCH_LABEL = {
        "ls": "Stitched Non-Ortho",
        "ortho": "Stitched Ortho",
    }
    groups_by_suffix = {
        suffix: [
            ("Source", "Source", COL_SOURCE),
            (
                _STITCH_LABEL.get(suffix, f"Stitched {suffix}"),
                f"Stitched - A_{suffix}",
                COL_TRANSFER,
            ),
            ("Target", "Target", COL_TARGET),
        ]
        for suffix in suffixes
    }

    w = 0.5

    for ax, suffix in zip(axes, suffixes, strict=False):
        groups = groups_by_suffix[suffix]
        for i, (label, model_name, color) in enumerate(groups):
            row = sub[sub["model"] == model_name]
            if row.empty:  # type:ignore
                continue
            ax.bar(
                i,
                row["mean"].to_numpy()[0],  # type:ignore
                w,
                color=color,
                yerr=row["std"].to_numpy()[0],  # type:ignore
                capsize=3,
                error_kw=dict(elinewidth=0.8),
                label=label,
            )

        ax.set_xticks(np.arange(len(groups)))
        ax.set_xticklabels(
            [g[0] for g in groups],
            fontsize=7,
            rotation=20,
            ha="right",
        )
        ax.tick_params(axis="x", which="both", bottom=False, top=False)
        ax.minorticks_off()
        ax.set_ylim(0, 1.12)
        ax.set_yticks(np.arange(0.0, 1.01, 0.2))
        ax.set_ylabel("Accuracy", fontsize=8)
        ax.axhline(1.0, color="grey", lw=0.7, ls="--")

        handles, labels_ = ax.get_legend_handles_labels()
        by_label = dict(zip(labels_, handles, strict=False))
        ax.legend(
            by_label.values(),
            by_label.keys(),
            fontsize=6,
            loc="lower right",
            bbox_to_anchor=(1.0, 0.0),
        )


def _roc_auc_row(
    axes: Sequence[Axes],
    roc_df: pd.DataFrame,
    split: Split,
    suffixes: tuple[str, ...] = ("ls", "ortho"),
) -> None:
    sub = roc_df[roc_df["split"] == split]

    vecs = [
        "v_S",
        "vmean_S",
        "v_T",
        "vmean_T",
        "v_fwd",
        "v_geo",
        "vmean_fwd",
        "vmean_geo",
    ]
    w = 0.28

    for ax, suffix in zip(axes, suffixes, strict=False):
        ax.set_xlim(-0.5, len(vecs) - 0.5)

        for i, vec in enumerate(vecs):
            if vec == "v_S" or vec == "vmean_S":
                if vec == "v_S":
                    row = sub[
                        (sub["classifier"] == "v_S") & (sub["data"] == "source data")
                    ]
                else:
                    row = sub[
                        (sub["classifier"] == "vmean_S")
                        & (sub["data"] == "source data")
                    ]
                if not row.empty:
                    ax.bar(
                        i,
                        row["mean"].to_numpy()[0],
                        w,
                        color=COL_SOURCE,
                        yerr=row["std"].to_numpy()[0],
                        capsize=3,
                        error_kw=dict(elinewidth=0.8),
                        label="source data",
                    )

            elif vec == "v_T" or vec == "vmean_T":
                # Extra maps use the generic roc-table label with their name.
                key = _TRANSFER_LABEL.get(suffix, f"transferred source data ({suffix})")
                if vec == "v_T":
                    r_tr = sub[(sub["classifier"] == "v_T") & (sub["data"] == key)]
                    r_tgt = sub[
                        (sub["classifier"] == "v_T") & (sub["data"] == "target data")
                    ]
                else:
                    r_tr = sub[(sub["classifier"] == "vmean_T") & (sub["data"] == key)]
                    r_tgt = sub[
                        (sub["classifier"] == "vmean_T")
                        & (sub["data"] == "target data")
                    ]

                if not r_tgt.empty:
                    ax.bar(
                        i - w / 2,
                        r_tgt["mean"].to_numpy()[0],
                        w,
                        color=COL_TARGET,
                        yerr=r_tgt["std"].to_numpy()[0],
                        capsize=3,
                        error_kw=dict(elinewidth=0.8),
                        label="target data",
                    )
                if not r_tr.empty:
                    ax.bar(
                        i + w / 2,
                        r_tr["mean"].to_numpy()[0],
                        w,
                        color=COL_TRANSFER,
                        yerr=r_tr["std"].to_numpy()[0],
                        capsize=3,
                        error_kw=dict(elinewidth=0.8),
                        label="transferred source data",
                    )

            else:
                clf = f"{vec}_{suffix}"
                r_tgt = sub[(sub["classifier"] == clf) & (sub["data"] == "target data")]
                r_tr = sub[
                    (sub["classifier"] == clf)
                    & (sub["data"] == "transferred source data")
                ]

                if not r_tgt.empty:
                    ax.bar(
                        i - w / 2,
                        r_tgt["mean"].to_numpy()[0],
                        w,
                        color=COL_TARGET,
                        yerr=r_tgt["std"].to_numpy()[0],
                        capsize=3,
                        error_kw=dict(elinewidth=0.8),
                    )
                if not r_tr.empty:
                    ax.bar(
                        i + w / 2,
                        r_tr["mean"].to_numpy()[0],
                        w,
                        color=COL_TRANSFER,
                        yerr=r_tr["std"].to_numpy()[0],
                        capsize=3,
                        error_kw=dict(elinewidth=0.8),
                    )

        ax.set_xticks(np.arange(len(vecs)))
        ax.set_xticklabels(
            [
                "v_S",
                "vmean_S",
                "v_T",
                "vmean_T",
                "v_fwd",
                "v_geo",
                "vmean_fwd",
                "vmean_geo",
            ],
            fontsize=7,
            rotation=30,
            ha="right",
        )
        ax.tick_params(axis="x", which="both", bottom=False, top=False)
        ax.minorticks_off()
        ax.set_ylim(0, 1.12)
        ax.set_yticks(np.arange(0.0, 1.01, 0.2))
        ax.set_ylabel("ROC-AUC", fontsize=8)
        ax.axhline(0.5, color="grey", lw=0.7, ls="--")

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles, strict=False))
        ax.legend(
            by_label.values(),
            by_label.keys(),
            fontsize=6,
            loc="upper right",
            bbox_to_anchor=(1.0, 1.0),
        )


def _cosim_row(
    axes: Sequence[Axes],
    cosim_df: pd.DataFrame,
    suffixes: tuple[str, ...] = ("ls", "ortho"),
) -> None:
    xlabels = ["v_fwd", "vmean_fwd", "v_geo", "vmean_geo"]
    x = np.arange(len(xlabels))
    w = 0.4

    for ax, suffix in zip(axes, suffixes, strict=False):
        pairs = [
            f"v_fwd_{suffix}",
            f"vmean_fwd_{suffix}",
            f"v_geo_{suffix}",
            f"vmean_geo_{suffix}",
        ]
        vT_means, vT_stds, vmT_means, vmT_stds = [], [], [], []
        for p in pairs:
            m, s = lookup_mean_std(cosim_df, "v_T", p)
            vT_means.append(m)
            vT_stds.append(s)
            m, s = lookup_mean_std(cosim_df, "vmean_T", p)
            vmT_means.append(m)
            vmT_stds.append(s)

        ax.bar(
            x - w / 2,
            vT_means,
            w,
            color=COL_TARGET,
            yerr=vT_stds,
            capsize=3,
            error_kw=dict(elinewidth=0.8),
            label="vs v_T",
        )
        ax.bar(
            x + w / 2,
            vmT_means,
            w,
            color="#C44E52",
            yerr=vmT_stds,
            capsize=3,
            error_kw=dict(elinewidth=0.8),
            label="vs vmean_T",
        )

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8)
        ax.set_ylabel("Cosine Sim", fontsize=8)
        ax.axhline(0, color="grey", lw=0.7, ls="--")
        ax.legend(fontsize=6, loc="best")


def _dotprod_row(
    axes: Sequence[Axes],
    dot_df: pd.DataFrame,
    suffixes: tuple[str, ...] = ("ls", "ortho"),
) -> None:
    xlabels = ["v_fwd", "vmean_fwd", "v_geo", "vmean_geo"]
    x = np.arange(len(xlabels))
    w = 0.4

    for ax, suffix in zip(axes, suffixes, strict=False):
        pairs = [
            f"v_fwd_{suffix}",
            f"vmean_fwd_{suffix}",
            f"v_geo_{suffix}",
            f"vmean_geo_{suffix}",
        ]
        vT_means, vT_stds, vmT_means, vmT_stds = [], [], [], []
        for p in pairs:
            m, s = lookup_mean_std(dot_df, "v_T", p)
            vT_means.append(m)
            vT_stds.append(s)
            m, s = lookup_mean_std(dot_df, "vmean_T", p)
            vmT_means.append(m)
            vmT_stds.append(s)

        ax.bar(
            x - w / 2,
            vT_means,
            w,
            color=COL_TARGET,
            yerr=vT_stds,
            capsize=3,
            error_kw=dict(elinewidth=0.8),
            label="vs v_T",
        )
        ax.bar(
            x + w / 2,
            vmT_means,
            w,
            color="#C44E52",
            yerr=vmT_stds,
            capsize=3,
            error_kw=dict(elinewidth=0.8),
            label="vs vmean_T",
        )

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8)
        ax.tick_params(axis="x", which="both", bottom=False, top=False)
        ax.minorticks_off()

        all_means = np.array(vT_means + vmT_means)
        all_stds = np.array(vT_stds + vmT_stds)
        y_min = (all_means - all_stds).min()
        y_max = (all_means + all_stds).max()
        y_range = y_max - y_min
        if y_range == 0:
            y_range = 1.0
        padding = y_range * 0.1
        ax.set_ylim(y_min - padding, y_max + padding)

        ax.axhline(0, color="grey", lw=0.7, ls="--")
        ax.set_ylabel("Dot Prod", fontsize=8)
        ax.legend(fontsize=6, loc="best")


def _steering_row(
    axes: Sequence[Axes],
    steering_npz: Npz,
    row_label: str,
    suffixes: tuple[str, ...] = ("ls", "ortho"),
) -> None:
    keys_by_suffix = {
        suffix: [
            "v_T",
            "vmean_T",
            f"v_fwd_{suffix}",
            f"v_geo_{suffix}",
            f"vmean_fwd_{suffix}",
            f"vmean_geo_{suffix}",
        ]
        for suffix in suffixes
    }

    if row_label == "Model Steering":
        v_model = np.logspace(0, np.log10(150), 80) - 1
        alpha_vals = np.r_[-v_model[:0:-1], v_model]

    elif row_label == "Classifier Steering":
        v_clf = np.logspace(0, np.log10(101), 19) - 1
        alpha_vals = np.r_[-v_clf[:0:-1], v_clf]
    else:
        raise ValueError(
            "row_label is not Model Steering or Classifier Steering I don't know which alphas to use for steering."
        )

    for ax, suffix in zip(axes, suffixes, strict=False):
        keys = keys_by_suffix[suffix]
        for key in keys:
            runs = steering_npz.get(key, [])
            if len(runs) == 0:
                continue
            arr = np.array(runs)
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            (line,) = ax.plot(
                alpha_vals,
                mean,
                label=key,
                lw=1.2,
                linestyle=concept_linestyle(key),
                color=concept_color(key),
            )
            ax.fill_between(
                alpha_vals,
                mean - std,
                mean + std,
                alpha=0.15,
                color=line.get_color(),
            )

        ax.set_xlabel("Alpha", fontsize=8)
        ax.set_ylabel(row_label, fontsize=8)
        ax.legend(fontsize=6, loc="best")
        ax.axhline(0, color="grey", lw=0.7, ls="--")


def plot_metric_overview(
    split: Split,
    files_dir: Path,
    figsize: tuple[float, float] | None = None,
    save_path_bool: bool = False,
    col_titles: tuple[str, ...] = ("Non-ortho. A", "Ortho. A"),
    suffixes: tuple[str, ...] = ("ls", "ortho"),
) -> Figure:
    """Generate a metric-overview figure for one data split.

    One metric column per map suffix; `col_titles` must line up with
    `suffixes`. Saved as `metric_overview1_{split}.png` for the default
    (ls, ortho) suffixes; any other combination is joined into the filename
    (e.g. `metric_overview1_identity_ortho_{split}.png`) so the variants
    don't overwrite each other.
    """
    if len(col_titles) != len(suffixes):
        raise ValueError(f"{col_titles} and {suffixes} differ in length")
    n_col = len(suffixes)
    if figsize is None:
        figsize = (8 * n_col, 22)
    acc_csv_path = files_dir / "aggregated_acc_models.csv"
    roc_csv_path = files_dir / "aggregated_roc_auc_summary.csv"
    cosim_csv_path = files_dir / "aggregated_cosim_summary.csv"
    dot_csv_path = files_dir / "aggregated_dot_summary.csv"
    model_steering_path = files_dir / "model_steering.npz"
    classifier_steering_path = files_dir / "clf_steering.npz"

    required = [
        acc_csv_path,
        roc_csv_path,
        cosim_csv_path,
        dot_csv_path,
        model_steering_path,
        classifier_steering_path,
    ]
    if not all(p.is_file() for p in required):
        missing = [str(p) for p in required if not p.is_file()]
        raise ValueError(f"Missing required files: {missing}")

    # -- load data -----------------------------------------------------------
    acc_df = pd.read_csv(acc_csv_path)
    roc_df = pd.read_csv(roc_csv_path)
    cosim_df = pd.read_csv(cosim_csv_path)
    dot_df = pd.read_csv(dot_csv_path)

    model_npz = dict(np.load(model_steering_path, allow_pickle=True))
    model_steering = {k: list(v) for k, v in model_npz.items()}

    cls_npz = dict(np.load(classifier_steering_path, allow_pickle=True))
    classifier_steering = {k: list(v) for k, v in cls_npz.items()}

    # -- layout: 6 rows x (1 + n_col) cols (label | one col per map) ---------
    fig = plt.figure(figsize=figsize, layout="constrained")
    fig.suptitle(
        f"Metric Overview - Split: {SPLIT_MAP[split]}",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    gs = GridSpec(
        6,
        1 + n_col,
        figure=fig,
        width_ratios=[0.10] + [1] * n_col,
        hspace=0.55,
        wspace=0.35,
    )

    row_titles = [
        "Model Accuracy",
        "ROC-AUC",
        "Cosine Sim\n(vs v_T and vmean_T)",
        "Model Steering",
        "Classifier Steering",
        "Dot Prod\n(vs v_T and vmean_T)",
    ]

    # -- build axes grid -----------------------------------------------------
    axes_grid = []
    for ri in range(6):
        row_axes = []
        for ci in range(n_col):
            ax = fig.add_subplot(gs[ri, ci + 1])
            row_axes.append(ax)
        axes_grid.append(row_axes)

        ax_lbl = fig.add_subplot(gs[ri, 0])
        ax_lbl.axis("off")
        ax_lbl.text(
            0.5,
            0.5,
            row_titles[ri],
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            rotation=90,
            transform=ax_lbl.transAxes,
        )

    for ci, ctitle in enumerate(col_titles):
        axes_grid[0][ci].set_title(ctitle, fontsize=11, fontweight="bold", pad=6)

    # -- populate rows -------------------------------------------------------
    _acc_models_row(axes=axes_grid[0], acc_df=acc_df, split=split, suffixes=suffixes)
    _roc_auc_row(axes=axes_grid[1], roc_df=roc_df, split=split, suffixes=suffixes)
    _cosim_row(axes=axes_grid[2], cosim_df=cosim_df, suffixes=suffixes)
    _steering_row(
        axes=axes_grid[3],
        steering_npz=model_steering,
        row_label="Model Steering",
        suffixes=suffixes,
    )
    _steering_row(
        axes=axes_grid[4],
        steering_npz=classifier_steering,
        row_label="Classifier Steering",
        suffixes=suffixes,
    )
    _dotprod_row(
        axes=axes_grid[5],
        dot_df=dot_df,
        suffixes=suffixes,
    )

    if save_path_bool:
        tag = "" if tuple(suffixes) == ("ls", "ortho") else "_" + "_".join(suffixes)
        save_path = files_dir / f"metric_overview1{tag}_{split}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved -> {save_path}")

    return fig


def main() -> None:
    from mthesis.utils.paths import get_git_root

    base = get_git_root() / "ckpts" / "mlp"
    for files_dir in sorted(p for p in base.glob("*/*") if p.is_dir()):
        try:
            fig = plot_metric_overview(
                split="test",
                files_dir=files_dir,
                save_path_bool=True,
            )
            plt.close(fig)
        except ValueError as e:
            logger.info(f"Skipping {files_dir}: {e}")


if __name__ == "__main__":
    main()
