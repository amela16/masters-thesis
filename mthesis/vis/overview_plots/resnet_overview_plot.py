"""Overview figure for the ResNet concept-transfer experiment.

Ported from the thesis `src/vis/plot_metrics_overview_resnet.py`. It reuses the
row builders in `mlp_overview_plot` (`_acc_models_row`, `_roc_auc_row`,
`_steering_row`) unchanged -- they only read the aggregated CSV / npz files,
which the ResNet pipeline writes in the same format -- and adds three
ResNet-specific panels:

  * a cosine-similarity *table* (each transferred vector vs v_T and vmean_T),
  * a garbage-truck accuracy + rank *table* (per model),
  * the two tow-truck steering metrics (accuracy and garbage-truck rank vs alpha).

The "Model Accuracy" bars (section 3) plot full 1000-way ImageNet top-1
accuracy, not garbage-truck recognition -- that narrower clean/watermark
breakdown is its own table.

The figure is organised into the four sections of the experiment:

  1. NO DATA           -- A diagnostics table, cosine-sim table.
  2. ACTIVATION DATA   -- ROC-AUC (garbage-truck val acts), classifier steering
                          (tow-truck val acts).
  3. IMAGENET, garbage -- model accuracy bars (1000-way ImageNet test),
                          garbage accuracy + garbage-rank table.
  4. IMAGENET, tow     -- model steering (frac garbage truck), tow accuracy and
                          garbage-truck rank vs alpha.

Run with:  python -m mthesis.vis.overview_plots.resnet_overview_plot

NOTE: the aggregated CSV / npz inputs come from a per-run aggregation step
(thesis `evaluate_runs`) not yet ported into mthesis; the functions read those
files when present and skip / raise otherwise.
"""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.table import Table
from matplotlib.transforms import Bbox

from mthesis.config import Split
from mthesis.utils.paths import get_git_root
from mthesis.vis.lookup_utils import find_row, lookup_mean_std
from mthesis.vis.overview_plots.mlp_overview_plot import (
    COL_TARGET,
    SPLIT_MAP,
    Npz,
    _acc_models_row,
    _roc_auc_row,
    _steering_row,
    concept_color,
    concept_linestyle,
)

# Canonical concept-vector keys used for steering (thesis `resnet_utils.STEER_KEYS`).
# The spectral-floor keys only exist on the fitted (non-baseline) runs; any key
# absent from a given run's aggregated npz is skipped by the plotters below.
STEER_KEYS = [
    "v_T",
    "vmean_T",
    "v_fwd_ortho",
    "v_geo_ortho",
    "vmean_fwd_ortho",
    "vmean_geo_ortho",
    "v_fwd_ls",
    "v_geo_ls",
    "vmean_fwd_ls",
    "vmean_geo_ls",
    "v_fwd_specfloor",
    "v_geo_specfloor",
    "vmean_fwd_specfloor",
    "vmean_geo_specfloor",
]

# Result folders to plot live at ckpts/resnet/<experiment>/<folder>/layer_<idx>/.
CUT_LAYERS = ["layer_2", "layer_3", "layer_4"]

# Model rows of the garbage-truck accuracy + rank table. The spectral-floor row
# is only populated for the fitted (non-baseline) experiment; elsewhere it shows
# "-" since no Stitched - A_specfloor model is built.
_ACC_MODELS = [
    ("Source", "Source"),
    ("Stitched (A_ls)", "Stitched - A_ls"),
    ("Stitched (A_specfloor)", "Stitched - A_specfloor"),
    ("Stitched (A_ortho)", "Stitched - A_ortho"),
    ("Target", "Target"),
]

# Transferred vectors, in (non-ortho | spectral-floor | ortho) order, for the
# cosine-sim table. specfloor rows render "-" when the map is absent.
_TRANSFER_VECS = [
    "v_fwd_ls",
    "v_geo_ls",
    "vmean_fwd_ls",
    "vmean_geo_ls",
    "v_fwd_specfloor",
    "v_geo_specfloor",
    "vmean_fwd_specfloor",
    "vmean_geo_specfloor",
    "v_fwd_ortho",
    "v_geo_ortho",
    "vmean_fwd_ortho",
    "vmean_geo_ortho",
]


def _render_table(
    ax: Axes, header: list[str], rows: list[list[str]], title: str | None = None
) -> Table:
    """Render a text table on `ax` with a bold, shaded header row."""
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10, fontweight="bold", pad=4)
    # bbox=[0,0,1,1] makes the table fill the whole axes instead of floating
    # centered, which is what left the big white bands above/below each table.
    table = ax.table(
        cellText=rows,
        colLabels=header,
        cellLoc="center",
        bbox=Bbox.from_bounds(0, 0, 1, 1),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (r, _c), cell in table.get_celld().items():
        if r == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#dddddd")
    return table


def _a_diagnostics_table(ax: Axes, diag_csv: Path) -> None:
    """Per-mapping A diagnostics: rank, residual, eigen/singular values, mean+/-std."""
    ax.axis("off")
    if not diag_csv.is_file():
        ax.text(0.5, 0.5, f"no {diag_csv.name}", ha="center", va="center", fontsize=9)
        return

    df = pd.read_csv(diag_csv)
    cols = [
        ("rank", "rank"),
        ("is_full_rank", "full rank"),
        ("test_rmse", "residual (test RMSE)"),
        ("test_mean_cosine_sim", "residual cos(y_hat,y)"),
        ("eig_abs_min", "|lambda| min"),
        ("eig_abs_max", "|lambda| max"),
        ("sigma_min", "sigma min"),
        ("sigma_max", "sigma max"),
        ("condition_number", "cond number"),
        ("v_geo_norm", "||v_geo||"),
        ("v_geo_over_v_fwd", "||v_geo|| / ||v_fwd||"),
    ]
    map_types = sorted(df["map_type"].unique())

    def fmt(series: pd.Series) -> str:
        if series.dtype == bool or set(series.dropna().unique()) <= {0.0, 1.0}:
            return f"{series.mean():.2f}"
        m, s = series.mean(), series.std()
        if abs(m) >= 1e4 or (abs(m) < 1e-3 and m != 0):
            return f"{m:.2e} ± {s:.1e}"
        return f"{m:.3f} ± {s:.3f}"

    header = ["metric"] + [f"A_{mt}" for mt in map_types]
    rows = []
    for key, label in cols:
        if key not in df.columns:
            continue
        row = [label]
        for mt in map_types:
            sub = df[df["map_type"] == mt][key]
            row.append(fmt(sub) if len(sub) else "-")
        rows.append(row)

    _render_table(ax, header, rows)


def _cosim_table(ax: Axes, cosim_csv: Path) -> None:
    """Table of cosine sim between each transferred vector and v_T / vmean_T."""
    ax.axis("off")
    if not cosim_csv.is_file():
        ax.text(0.5, 0.5, f"no {cosim_csv.name}", ha="center", va="center", fontsize=9)
        return
    df = pd.read_csv(cosim_csv)

    def lookup(anchor: str, other: str) -> str:
        r = find_row(df, anchor, other)
        if r is None:
            return "-"
        return f"{r['mean']:.3f} ± {r['std']:.3f}"

    # Canonical vectors first, then any extra-map vectors present in the CSV.
    present = set(df["vec1"]).union(df["vec2"])
    extra_vecs = sorted(
        v
        for v in present
        if v.split("_")[0] in ("v", "vmean")
        and ("_fwd_" in v or "_geo_" in v)
        and v not in _TRANSFER_VECS
    )
    header = ["transferred vector", "cos vs v_T", "cos vs vmean_T"]
    rows = [
        [v, lookup("v_T", v), lookup("vmean_T", v)] for v in _TRANSFER_VECS + extra_vecs
    ]
    _render_table(ax, header, rows)


def _cosim_vecs(suffix: str) -> list[str]:
    """Transferred vectors of one map suffix, in fwd/geo x v/vmean order."""
    return [
        f"v_fwd_{suffix}",
        f"v_geo_{suffix}",
        f"vmean_fwd_{suffix}",
        f"vmean_geo_{suffix}",
    ]


def _cosim_row(
    axes: Sequence[Axes],
    cosim_csv: Path,
    suffixes: tuple[str, ...] = ("ls", "ortho"),
) -> None:
    """Grouped bar plot of cos(transferred vector, v_T) and cos(., vmean_T).

    One column per map suffix; bar height is the per-run mean, error bars the std.
    """
    df = pd.read_csv(cosim_csv) if cosim_csv.is_file() else None

    anchors = [("v_T", COL_TARGET), ("vmean_T", "#C44E52")]
    w = 0.4
    for ax, suffix in zip(axes, suffixes, strict=False):
        if df is None:
            ax.text(
                0.5, 0.5, f"no {cosim_csv.name}", ha="center", va="center", fontsize=9
            )
            ax.axis("off")
            continue
        vecs = _cosim_vecs(suffix)
        x = np.arange(len(vecs))
        for j, (anchor, color) in enumerate(anchors):
            means, stds = zip(
                *(lookup_mean_std(df, anchor, v, default_mean=np.nan) for v in vecs),
                strict=False,
            )
            ax.bar(
                x + (j - 0.5) * w,
                means,
                w,
                yerr=stds,
                capsize=3,
                error_kw=dict(elinewidth=0.8),
                color=color,
                label=f"cos vs {anchor}",
            )
        ax.axhline(0, color="grey", lw=0.7, ls="--")
        ax.set_ylim(-1.05, 1.05)
        ax.set_xticks(x)
        ax.set_xticklabels(vecs, fontsize=7, rotation=30, ha="right")
        ax.tick_params(axis="x", which="both", bottom=False, top=False)
        ax.set_ylabel("Cosine sim", fontsize=8)
        ax.legend(fontsize=6, loc="best")


def _cut_label(files_dir: Path) -> str:
    """Human-readable cut-layer label; for baseline dirs include the parent."""
    return (
        files_dir.name
        if files_dir.name.startswith("layer_")
        else f"{files_dir.parent.name}/{files_dir.name}"
    )


def _acc_rank_table(ax: Axes, breakdown_csv: Path, split: Split) -> None:
    """Per-model garbage-truck accuracy + mean rank, split by clean vs watermark.

    Keeps "recognises a garbage truck" (clean) apart from "watermark derailed
    the prediction" (watermark), which a single mixed accuracy conflates.
    """
    ax.axis("off")
    if not breakdown_csv.is_file():
        ax.text(
            0.5, 0.5, f"no {breakdown_csv.name}", ha="center", va="center", fontsize=9
        )
        return
    df = pd.read_csv(breakdown_csv)

    def cell(model: str, mean_col: str, std_col: str, fmt_str: str) -> str:
        r = df[(df["model"] == model) & (df["split"].str.lower() == split)]
        if r.empty:
            return "-"
        return fmt_str.format(r[mean_col].to_numpy()[0], r[std_col].to_numpy()[0])

    # Canonical rows first; any further stitched models in the CSV (extra maps
    # such as cond bands) are inserted before the Target row.
    known = [m for _, m in _ACC_MODELS]
    extra_models = sorted(
        m for m in df["model"].unique() if m.startswith("Stitched") and m not in known
    )
    acc_models = (
        _ACC_MODELS[:-1]
        + [(f"Stitched ({m.removeprefix('Stitched - ')})", m) for m in extra_models]
        + _ACC_MODELS[-1:]
    )

    header = ["model", "acc clean", "acc watermark", "rank clean", "rank watermark"]
    rows = [
        [
            label,
            cell(m, "acc_clean_mean", "acc_clean_std", "{:.3f} ± {:.3f}"),
            cell(m, "acc_wm_mean", "acc_wm_std", "{:.3f} ± {:.3f}"),
            cell(m, "rank_clean_mean", "rank_clean_std", "{:.1f} ± {:.1f}"),
            cell(m, "rank_wm_mean", "rank_wm_std", "{:.1f} ± {:.1f}"),
        ]
        for label, m in acc_models
    ]
    _render_table(ax, header, rows)


def _metric_steer_plot(
    ax: Axes, npz: Npz, ylabel: str, title: str, keys: list[str] | None = None
) -> None:
    """Concept-vector curves (mean +/- std over runs) for one model-steering
    metric, over the model-steering alpha range. `keys` restricts which concept
    vectors are drawn (default: all STEER_KEYS); pass one map's keys to get a
    per-A-map panel.
    """
    v = np.logspace(0, np.log10(150), 80) - 1
    alphas = np.r_[-v[:0:-1], v]
    for key in keys if keys is not None else STEER_KEYS:
        runs = npz.get(key, [])
        if len(runs) == 0:
            continue
        arr = np.array(runs)
        mean, std = arr.mean(axis=0), arr.std(axis=0)
        (line,) = ax.plot(
            alphas,
            mean,
            label=key,
            lw=1.0,
            linestyle=concept_linestyle(key),
            color=concept_color(key),
        )
        ax.fill_between(
            alphas, mean - std, mean + std, alpha=0.12, color=line.get_color()
        )
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Alpha", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.legend(fontsize=5, loc="best")


def _steer_keys_for_suffix(suffix: str) -> list[str]:
    """The transferred concept-vector keys for one A-map, plus the v_T / vmean_T
    targets as a shared reference (same convention as `_steering_row`).
    """
    return [
        "v_T",
        "vmean_T",
        f"v_fwd_{suffix}",
        f"v_geo_{suffix}",
        f"vmean_fwd_{suffix}",
        f"vmean_geo_{suffix}",
    ]


def _load_npz(path: Path) -> Npz:
    if not path.is_file():
        return {}
    return {k: list(v) for k, v in dict(np.load(path, allow_pickle=True)).items()}


def plot_tow_truck_acc(
    files_dir: Path,
    save_path_bool: bool = True,
    col_titles: tuple[str, ...] = ("Non-ortho. A", "Ortho. A"),
    title_suffix: str = "",
    suffixes: tuple[str, ...] = ("ls", "ortho"),
) -> Figure | None:
    """Standalone tow-truck-accuracy figure: one panel per A-map, each showing
    the fraction of tow-truck val images still predicted as tow truck vs alpha.
    Split out of the overview's last row so it reads on its own.
    """
    tow_acc = _load_npz(files_dir / "model_steering_towacc.npz")
    if not tow_acc:
        logger.warning(
            f"Skipping tow-truck-acc figure: missing model_steering_towacc.npz in {files_dir}"
        )
        return None
    n_col = len(suffixes)
    fig, axes = plt.subplots(
        1, n_col, figsize=(6 * n_col, 5), layout="constrained", squeeze=False
    )
    fig.suptitle(
        f"Tow-truck accuracy under model steering -- cut {_cut_label(files_dir)}"
        f"{title_suffix}",
        fontsize=13,
        fontweight="bold",
    )
    for ci, suffix in enumerate(suffixes):
        title = col_titles[ci] if ci < len(col_titles) else suffix
        _metric_steer_plot(
            axes[0][ci],
            tow_acc,
            "Frac. tow truck",
            title,
            keys=_steer_keys_for_suffix(suffix),
        )
    if save_path_bool:
        save_path = files_dir / "resnet_tow_truck_acc.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved -> {save_path}")
    return fig


def plot_clf_steer_watermark(
    files_dir: Path,
    save_path_bool: bool = True,
    col_titles: tuple[str, ...] = ("Non-ortho. A", "Ortho. A"),
    title_suffix: str = "",
    suffixes: tuple[str, ...] = ("ls", "ortho"),
) -> Figure | None:
    """Standalone classifier-steering figure on the WATERMARKED tow-truck val
    activations (one panel per A-map). The clean-image counterpart is the
    "Classifier Steering" row of the overview; this reads clf_steering_wm.npz,
    written by evaluate_runs from the watermark-stamped sweep.
    """
    clf_wm = _load_npz(files_dir / "clf_steering_wm.npz")
    if not clf_wm:
        logger.warning(
            f"Skipping watermark clf-steering figure: missing clf_steering_wm.npz in {files_dir}"
        )
        return None
    n_col = len(suffixes)
    fig, axes = plt.subplots(
        1, n_col, figsize=(6 * n_col, 5), layout="constrained", squeeze=False
    )
    fig.suptitle(
        f"Classifier steering on watermarked tow-truck val acts -- "
        f"cut {_cut_label(files_dir)}{title_suffix}",
        fontsize=13,
        fontweight="bold",
    )
    # Reuse the shared row builder: it draws the classifier alpha range, the
    # per-concept linestyles and the consistent concept colours for each panel.
    _steering_row(
        axes=axes[0],
        steering_npz=clf_wm,
        row_label="Classifier Steering",
        suffixes=suffixes,
    )
    for ci, title in enumerate(col_titles[:n_col]):
        axes[0][ci].set_title(title, fontsize=11, fontweight="bold", pad=6)
        axes[0][ci].set_ylabel("Fraction predicted positive", fontsize=8)
    if save_path_bool:
        save_path = files_dir / "resnet_clf_steer_watermark.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved -> {save_path}")
    return fig


def plot_metric_overview(
    split: Split,
    files_dir: Path,
    save_path_bool: bool = True,
    col_titles: tuple[str, ...] = ("Non-ortho. A", "Ortho. A"),
    title_suffix: str = "",
    suffixes: tuple[str, ...] = ("ls", "ortho"),
) -> Figure | None:
    """Build the 4-section ResNet overview for one split (one cut layer).

    One metric column per map suffix. `col_titles` relabels them (e.g.
    ("Random A", "Identity A") for the baseline figure, or a third
    "Spectral-floor A" column for the fitted experiment); `suffixes` must line
    up with `col_titles`. `title_suffix` is appended to the figure title.

    Saved as `resnet_metric_overview_{split}.png` for the default (ls, ortho)
    suffixes; any other suffix combination is joined into the filename (e.g.
    `resnet_metric_overview_specfloor_ortho_{split}.png`) so the variants
    don't overwrite each other.
    """
    if len(col_titles) != len(suffixes):
        raise ValueError(f"{col_titles} and {suffixes} differ in length")
    n_col = len(suffixes)
    acc_csv = files_dir / "aggregated_acc_models.csv"
    breakdown_csv = files_dir / "aggregated_acc_breakdown.csv"
    roc_csv = files_dir / "aggregated_roc_auc_summary.csv"
    cosim_csv = files_dir / "aggregated_cosim_summary.csv"
    model_steering = files_dir / "model_steering.npz"
    clf_steering = files_dir / "clf_steering.npz"
    gtruck_rank_npz = files_dir / "model_steering_gtruckrank.npz"

    required = [acc_csv, roc_csv, cosim_csv, model_steering, clf_steering]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing aggregated files in {files_dir}: {missing}. "
            "Run the ResNet experiment / aggregation first."
        )

    acc_df = pd.read_csv(acc_csv)
    roc_df = pd.read_csv(roc_csv)
    model_npz = _load_npz(model_steering)
    clf_npz = _load_npz(clf_steering)
    gtruck_rank = _load_npz(gtruck_rank_npz)

    # 7 content rows; col 0 holds the rotated row label, cols 1-2 the panels.
    # The A-diagnostics and cosine-sim *tables* now live in their own figures
    # (plot_a_diagnostics / plot_cosim_table); here cosine sim is a bar plot.
    cut_label = _cut_label(files_dir)
    fig = plt.figure(
        figsize=(8 * n_col, 19),
        layout=ConstrainedLayoutEngine(hspace=0.03, wspace=0.03),
    )
    fig.suptitle(
        f"ResNet concept transfer -- cut {cut_label} -- "
        f"Split: {SPLIT_MAP[split]}{title_suffix}",
        fontsize=14,
        fontweight="bold",
    )
    # The acc/rank table row (4) has only a few model rows, so it is kept short.
    gs = GridSpec(
        7,
        1 + n_col,
        figure=fig,
        width_ratios=[0.13] + [1] * n_col,
        height_ratios=[1.0, 1.0, 1.0, 1.0, 0.6, 1.0, 1.0],
    )

    # (row_index, label, is_full_width)
    row_spec = [
        (0, "Cosine Sim\nvs v_T / vmean_T", False),
        (1, "ROC-AUC\n(g-truck val acts)", False),
        (2, "Classifier Steering\n(tow-truck val acts)", False),
        (3, "Model Accuracy\n(ImageNet test, 1000-way)", False),
        (4, "Acc + g-truck rank\n(g-truck val)", True),
        (5, "Model Steering\n(tow-truck val)", False),
        (6, "G-truck rank\n(tow-truck val, vs α)", False),
    ]
    axes = {}
    for ri, label, full in row_spec:
        ax_lbl = fig.add_subplot(gs[ri, 0])
        ax_lbl.axis("off")
        ax_lbl.text(
            0.5,
            0.5,
            label,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            rotation=90,
            transform=ax_lbl.transAxes,
        )
        if full:
            axes[ri] = [fig.add_subplot(gs[ri, 1:])]
        else:
            axes[ri] = [fig.add_subplot(gs[ri, c]) for c in range(1, 1 + n_col)]

    # Column headers (one per map) on the first per-map row (cosine sim).
    for ci, title in enumerate(col_titles):
        axes[0][ci].set_title(title, fontsize=11, fontweight="bold", pad=6)

    # --- Section 1: no data (cosine sim bar plot) ---------------------------
    _cosim_row(axes=axes[0], cosim_csv=cosim_csv, suffixes=suffixes)

    # --- Section 2: activation data -----------------------------------------
    _roc_auc_row(axes=axes[1], roc_df=roc_df, split=split, suffixes=suffixes)
    _steering_row(
        axes=axes[2],
        steering_npz=clf_npz,
        row_label="Classifier Steering",
        suffixes=suffixes,
    )

    # --- Section 3: ImageNet, garbage-truck val -----------------------------
    _acc_models_row(axes=axes[3], acc_df=acc_df, split=split, suffixes=suffixes)
    _acc_rank_table(axes[4][0], breakdown_csv, split)

    # --- Section 4: ImageNet, tow-truck val ---------------------------------
    _steering_row(
        axes=axes[5],
        steering_npz=model_npz,
        row_label="Model Steering",
        suffixes=suffixes,
    )
    # Garbage-truck rank, one panel per A-map (col i == suffixes[i]). Tow-truck
    # accuracy moved to its own figure (plot_tow_truck_acc).
    for ci, suffix in enumerate(suffixes):
        _metric_steer_plot(
            axes[6][ci],
            gtruck_rank,
            "Mean rank",
            col_titles[ci],
            keys=_steer_keys_for_suffix(suffix),
        )

    if save_path_bool:
        tag = "" if tuple(suffixes) == ("ls", "ortho") else "_" + "_".join(suffixes)
        save_path = files_dir / f"resnet_metric_overview{tag}_{split}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved -> {save_path}")
    return fig


def plot_a_diagnostics(files_dir: Path, save_path_bool: bool = True) -> Figure | None:
    """Standalone A-diagnostics table figure (split-independent)."""
    diag_csv = files_dir / "aggregated_A_diagnostics.csv"
    if not diag_csv.is_file():
        logger.warning(f"Skipping A-diagnostics figure: missing {diag_csv}")
        return None
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    fig.suptitle(
        f"A diagnostics -- cut {_cut_label(files_dir)}",
        fontsize=12,
        fontweight="bold",
    )
    _a_diagnostics_table(ax, diag_csv)
    if save_path_bool:
        save_path = files_dir / "resnet_A_diagnostics.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved -> {save_path}")
    return fig


def plot_cosim_table(files_dir: Path, save_path_bool: bool = True) -> Figure | None:
    """Standalone cosine-sim table figure (split-independent)."""
    cosim_csv = files_dir / "aggregated_cosim_summary.csv"
    if not cosim_csv.is_file():
        logger.warning(f"Skipping cosine-sim table figure: missing {cosim_csv}")
        return None
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    fig.suptitle(
        f"Cosine sim vs v_T / vmean_T -- cut {_cut_label(files_dir)}",
        fontsize=12,
        fontweight="bold",
    )
    _cosim_table(ax, cosim_csv)
    if save_path_bool:
        save_path = files_dir / "resnet_cosim_table.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved -> {save_path}")
    return fig


def main() -> None:
    base = get_git_root() / "ckpts" / "resnet"
    for files_dir in sorted(base.glob("*/*/layer_*")):
        if not files_dir.is_dir() or files_dir.name == "baseline":
            continue
        # (files_dir, col_titles, title_suffix, suffixes, render_standalone) for
        # the fitted overview (three maps: ls | spectral-floor | ortho), its
        # specfloor-vs-ortho companion (overview only), and, if present, the
        # 2-map baseline control overview (random | identity).
        targets = [
            (
                files_dir,
                ("Non-ortho. A", "Spectral-floor A", "Ortho. A"),
                "",
                ("ls", "specfloor", "ortho"),
                True,
            ),
            (
                files_dir,
                ("Spectral-floor A", "Ortho. A"),
                "",
                ("specfloor", "ortho"),
                False,
            ),
        ]
        bdir = files_dir / "baseline"
        if bdir.is_dir():
            targets.append(
                (
                    bdir,
                    ("Random A", "Identity A"),
                    " [baseline: random vs identity A]",
                    ("ls", "ortho"),
                    True,
                )
            )
        for d, col_titles, suffix, suffixes, render_standalone in targets:
            # Split-independent standalone figures, rendered once per directory
            # (skipped for the specfloor-vs-ortho companion target, which shares
            # its directory with the 3-map fitted overview). Close every figure
            # right after saving -- main() can produce dozens across all layer
            # dirs and they otherwise stay in memory.
            standalone = (
                (
                    plot_a_diagnostics(d),
                    plot_cosim_table(d),
                    plot_clf_steer_watermark(
                        d, col_titles=col_titles, title_suffix=suffix, suffixes=suffixes
                    ),
                )
                if render_standalone
                else ()
            )
            for extra_fig in standalone:
                if extra_fig is not None:
                    plt.close(extra_fig)
            for split in ("train", "val", "test"):
                try:
                    fig = plot_metric_overview(
                        split=split,
                        files_dir=d,
                        save_path_bool=True,
                        col_titles=col_titles,
                        title_suffix=suffix,
                        suffixes=suffixes,
                    )
                    plt.close(fig)
                except FileNotFoundError as e:
                    logger.info(f"Skipping {d} [{split}]: {e}")


if __name__ == "__main__":
    main()
