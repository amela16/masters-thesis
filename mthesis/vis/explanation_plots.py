"""Figures for the explanation outputs of one experiment configuration.

Reads the files written by the explanation scripts under one config directory
(``files_dir``, e.g. ``ckpts/mlp/zero_vs_one/vary_data_fix_models``):

    explanations/heatmap_cosine_sims_all_runs.csv  -> heatmap_similarity.png
    run_*/explanations/faithfulness_curves.npz     -> faithfulness_curves.png
      (+ faithfulness.csv for sample labels)          faithfulness_auc.png
    explanations/watermark_focus_all_runs.csv      -> watermark_focus.png

Figures land in ``<files_dir>/explanations/``. Every plot function skips itself
when its inputs are missing, so the same CLI serves both architectures:

    python -m mthesis.vis.explanation_plots --files-dir ckpts/mlp/zero_vs_one/vary_data_fix_models

Faithfulness is recomputed from the RAW curves in faithfulness_curves.npz, not
read from faithfulness.csv: the normalized AUC divides by the endpoint logit
gap, so images where the probe sits near its decision boundary (gap ~ 0 while
the curve still swings) produce arbitrarily large values. Curves whose gap is
below ``MIN_GAP_FRACTION`` of their total excursion are therefore dropped, and
the AUC panel shows median/IQR boxes. The per-image CSVs stay untouched; this
filter exists only here, at presentation time.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

# Curves with |f(x) - f(baseline)| below this fraction of the curve pair's
# total logit excursion are dropped (normalization would blow up).
MIN_GAP_FRACTION = 0.1

# Fixed head order (quality-sorted: references, then maps, then control) and
# fixed hue per entity: one hue per affine map, fwd/geo split by line style /
# marker fill, rand in neutral gray. Palette order validated CVD-safe.
HEAD_ORDER = [
    "src",
    "tgt",
    "fwd_ortho",
    "geo_ortho",
    "fwd_specfloor",
    "geo_specfloor",
    "fwd_ls",
    "geo_ls",
    "rand",
]
HEAD_COLOR = {
    "src": "#2a78d6",
    "tgt": "#1baf7a",
    "fwd_ortho": "#4a3aa7",
    "geo_ortho": "#4a3aa7",
    "fwd_specfloor": "#eda100",
    "geo_specfloor": "#eda100",
    "fwd_ls": "#eb6834",
    "geo_ls": "#eb6834",
    "rand": "#898781",
}

INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"


def _is_dashed(head: str) -> bool:
    """geo_* and rand are dashed; fwd_*, src, tgt solid."""
    return head.startswith("geo_") or head == "rand"


def _style_ax(ax: Axes, grid_axis: Literal["both", "x", "y"] = "x") -> None:
    """Recessive chrome: hairline grid, muted ticks, no top/right spines."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(INK_2)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


# Fallback hues for heads of extra maps not in HEAD_COLOR (e.g. cond bands);
# fwd/geo of one map share a hue, like the fixed entries above.
EXTRA_HEAD_COLORS = ["#c23f95", "#0e9594", "#8a6d3b", "#5b8c2a"]
_extra_color_by_map: dict[str, str] = {}


def _head_color(head: str) -> str:
    if head in HEAD_COLOR:
        return HEAD_COLOR[head]
    base = head.split("_", 1)[1] if head.startswith(("fwd_", "geo_")) else head
    if base not in _extra_color_by_map:
        _extra_color_by_map[base] = EXTRA_HEAD_COLORS[
            len(_extra_color_by_map) % len(EXTRA_HEAD_COLORS)
        ]
    return _extra_color_by_map[base]


def _ordered(present: list[str]) -> list[str]:
    """Known heads in canonical order, then extra-map heads, control last."""
    known = [h for h in HEAD_ORDER if h in present and h != "rand"]
    unknown = sorted(h for h in present if h not in HEAD_ORDER)
    tail = ["rand"] if "rand" in present else []
    return known + unknown + tail


def _save(fig: Figure, save_path: Path | None) -> None:
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved {save_path}")


# ---------------------------------------------------------------------------
# Heatmap similarity (cosine + spearman, src vs every other head)
# ---------------------------------------------------------------------------

METRIC_LABEL = {
    "cosine_sim": "cosine similarity",
    "cosine_sim_pooled": "cosine (16x16 pooled)",
    "spearman": "Spearman rank corr.",
    "spearman_pooled": "Spearman (16x16 pooled)",
}


def plot_heatmap_similarity(
    files_dir: Path, save_path: Path | None = None
) -> Figure | None:
    """Dot plot of src-vs-other heatmap similarity per head.

    Small dots: one per run (mean over that run's images). Large marker:
    grand mean +- std across all images. Rows facet by variant when present
    (ResNet clean/wm); columns are the metrics found in the CSV.
    """
    csv = files_dir / "explanations" / "heatmap_cosine_sims_all_runs.csv"
    if not csv.exists():
        logger.warning(f"skip heatmap similarity ({csv} missing)")
        return None
    df = pd.read_csv(csv)

    metrics = [m for m in METRIC_LABEL if m in df.columns]
    groups = sorted(df["variant"].unique()) if "variant" in df.columns else [None]
    heads = _ordered([p.removeprefix("src_vs_") for p in df["pair"].unique()])
    ypos = {h: i for i, h in enumerate(reversed(heads))}

    fig, axes = plt.subplots(
        len(groups),
        len(metrics),
        figsize=(2.9 * len(metrics), 0.42 * len(heads) * len(groups) + 1.2),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for gi, group in enumerate(groups):
        sub_g = df if group is None else df[df["variant"] == group]
        for mi, metric in enumerate(metrics):
            ax = axes[gi][mi]
            for head in heads:
                sub = sub_g[sub_g["pair"] == f"src_vs_{head}"]
                color = _head_color(head)
                y = ypos[head]
                per_run = sub.groupby("run")[metric].mean()
                ax.plot(
                    per_run.values,
                    np.full(len(per_run), y),
                    "o",
                    ms=3.5,
                    color=color,
                    alpha=0.45,
                    mew=0,
                )
                ax.errorbar(
                    sub[metric].mean(),
                    y,
                    xerr=sub[metric].std(),
                    fmt="D" if _is_dashed(head) else "o",
                    ms=6,
                    color=color,
                    mfc=color if not _is_dashed(head) else "white",
                    mec=color,
                    capsize=2.5,
                    elinewidth=1.4,
                    zorder=3,
                )
            ax.axvline(0, color=BASELINE, linewidth=0.9)
            _style_ax(ax, grid_axis="x")
            if gi == 0:
                ax.set_title(METRIC_LABEL[metric], fontsize=9, color=INK)
            if mi == 0:
                label = "heatmap of" if group is None else f"{group}\nheatmap of"
                ax.set_ylabel(label, fontsize=8, color=INK_2)
        axes[gi][0].set_yticks(list(ypos.values()))
        axes[gi][0].set_yticklabels(list(ypos.keys()), fontsize=8)

    fig.suptitle(
        "IG heatmap similarity to the source head "
        "(small dots: run means; marker: mean ± std)",
        fontsize=10,
        color=INK,
    )
    _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# Faithfulness (normalized deletion/insertion curves + AUC boxes)
# ---------------------------------------------------------------------------


def _load_normalized_curves(
    files_dir: Path,
) -> tuple[dict, np.ndarray, list[str], list[str], int, int] | None:
    """Valid normalized curves of every run, keyed ``(group, head, kind)``.

    Groups come from the ``variant`` column of each run's faithfulness.csv
    (ResNet clean/wm); without one there is a single ``None`` group. Returns
    ``(curves, fractions, groups, heads, n_valid, n_total)`` or None when no
    run has curve files.
    """
    npz_paths = sorted(files_dir.glob("run_*/explanations/faithfulness_curves.npz"))
    if not npz_paths:
        return None

    curves: dict = {}
    fractions = np.empty(0)
    heads_present: list[str] = []
    groups_present: list[str] = []
    n_valid = n_total = 0

    for npz_path in npz_paths:
        data = np.load(npz_path)
        fractions = data["fractions"]
        meta = pd.read_csv(npz_path.parent / "faithfulness.csv")
        heads = [
            k.removeprefix("deletion_") for k in data.files if k.startswith("deletion_")
        ]
        for head in heads:
            if head not in heads_present:
                heads_present.append(head)
            dele, ins = data[f"deletion_{head}"], data[f"insertion_{head}"]
            # Row i of the arrays is the i-th CSV row of this head (same order).
            rows = meta[meta["head"] == head].reset_index(drop=True)
            labels = (
                rows["variant"]
                if "variant" in rows.columns
                else pd.Series([None] * len(rows))
            )
            for i, group in enumerate(labels):
                if group not in groups_present:
                    groups_present.append(group)
                n_total += 1
                f_full, f_base = dele[i, 0], dele[i, -1]
                gap = f_full - f_base
                exc = max(dele[i].max(), ins[i].max()) - min(
                    dele[i].min(), ins[i].min()
                )
                if exc <= 0 or abs(gap) < MIN_GAP_FRACTION * exc:
                    continue
                n_valid += 1
                for kind, c in (("deletion", dele[i]), ("insertion", ins[i])):
                    curves.setdefault((group, head, kind), []).append(
                        (c - f_base) / gap
                    )

    return (
        curves,
        fractions,
        sorted(groups_present, key=str),
        _ordered(heads_present),
        n_valid,
        n_total,
    )


def _head_legend(heads: list[str]) -> list[Line2D]:
    return [
        Line2D(
            [],
            [],
            color=_head_color(h),
            linestyle="--" if _is_dashed(h) else "-",
            linewidth=1.8,
            label=h,
        )
        for h in heads
    ]


def plot_faithfulness_curves(
    files_dir: Path, save_path: Path | None = None
) -> Figure | None:
    """Mean normalized deletion/insertion curve per head.

    1 = full-image logit, 0 = baseline logit. Faithful heatmaps drop fast
    under deletion and rise fast under insertion. Curves failing the endpoint
    gap filter are excluded (count reported on the figure).
    """
    loaded = _load_normalized_curves(files_dir)
    if loaded is None:
        logger.info(
            f"skip faithfulness curves (no run_*/explanations npz in {files_dir})"
        )
        return None
    curves, fractions, groups, heads, n_valid, n_total = loaded

    fig, axes = plt.subplots(
        len(groups),
        2,
        figsize=(7.6, 3.0 * len(groups)),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for gi, group in enumerate(groups):
        for ki, kind in enumerate(("deletion", "insertion")):
            ax = axes[gi][ki]
            for head in heads:
                cs = curves.get((group, head, kind))
                if not cs:
                    continue
                mean = np.stack(cs).mean(axis=0)
                ax.plot(
                    fractions,
                    mean,
                    color=_head_color(head),
                    linestyle="--" if _is_dashed(head) else "-",
                    linewidth=1.8,
                )
            for ref in (0.0, 1.0):
                ax.axhline(ref, color=BASELINE, linewidth=0.8)
            _style_ax(ax, grid_axis="y")
            title = kind if group is None else f"{kind} ({group})"
            ax.set_title(title, fontsize=9, color=INK)
            if gi == len(groups) - 1:
                ax.set_xlabel("fraction of pixels occluded", fontsize=8, color=INK_2)
            if ki == 0:
                ax.set_ylabel("normalized concept logit", fontsize=8, color=INK_2)

    fig.legend(
        handles=_head_legend(heads),
        fontsize=8,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(0.99, 0.5),
        labelcolor=INK_2,
    )
    fig.suptitle(
        f"Faithfulness curves, mean over {n_valid} valid of {n_total} curves "
        f"(gap filter {MIN_GAP_FRACTION:.0%})",
        fontsize=10,
        color=INK,
    )
    _save(fig, save_path)
    return fig


def plot_faithfulness_auc(
    files_dir: Path, save_path: Path | None = None
) -> Figure | None:
    """Median/IQR boxes of the normalized deletion/insertion AUC per head.

    Same validity filter as the curve figure; whisker fliers hidden (the
    filtered per-image values remain available in faithfulness_all_runs.csv).
    Low deletion AUC and high insertion AUC = faithful.
    """
    loaded = _load_normalized_curves(files_dir)
    if loaded is None:
        logger.info(f"skip faithfulness AUC (no run_*/explanations npz in {files_dir})")
        return None
    curves, fractions, groups, heads, n_valid, n_total = loaded

    fig, axes = plt.subplots(
        len(groups),
        2,
        figsize=(7.6, 0.42 * len(heads) * len(groups) + 1.4),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    ypos = {h: i for i, h in enumerate(reversed(heads))}
    for gi, group in enumerate(groups):
        for ki, kind in enumerate(("deletion", "insertion")):
            ax = axes[gi][ki]
            for head in heads:
                cs = curves.get((group, head, kind))
                if not cs:
                    continue
                aucs = [float(np.trapezoid(c, fractions)) for c in cs]
                color = _head_color(head)
                box = ax.boxplot(
                    aucs,
                    positions=[ypos[head]],
                    orientation="horizontal",
                    widths=0.55,
                    showfliers=False,
                    patch_artist=True,
                )
                box["boxes"][0].set(facecolor="white", edgecolor=color, linewidth=1.4)
                box["medians"][0].set(color=color, linewidth=2.0)
                for part in ("whiskers", "caps"):
                    for artist in box[part]:
                        artist.set(color=color, linewidth=1.1)
            for ref in (0.0, 1.0):
                ax.axvline(ref, color=BASELINE, linewidth=0.8)
            _style_ax(ax, grid_axis="x")
            title = kind if group is None else f"{kind} ({group})"
            ax.set_title(title, fontsize=9, color=INK)
            if gi == len(groups) - 1:
                ax.set_xlabel("normalized AUC", fontsize=8, color=INK_2)
        axes[gi][0].set_yticks(list(ypos.values()))
        axes[gi][0].set_yticklabels(list(ypos.keys()), fontsize=8)

    fig.suptitle(
        f"Faithfulness AUC (median/IQR, {n_valid} valid of {n_total} curves; "
        "deletion low + insertion high = faithful)",
        fontsize=10,
        color=INK,
    )
    _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# Watermark focus (ResNet only)
# ---------------------------------------------------------------------------


def plot_watermark_focus(
    files_dir: Path, save_path: Path | None = None
) -> Figure | None:
    """Share of |attribution| inside the watermark box, per head and variant.

    The ``rand`` row is the chance level (its heatmap has no reason to prefer
    the box beyond its area fraction).
    """
    csv = files_dir / "explanations" / "watermark_focus_all_runs.csv"
    if not csv.exists():
        logger.warning(f"skip watermark focus ({csv} missing)")
        return None
    df = pd.read_csv(csv)

    heads = _ordered(list(df["head"].unique()))
    ypos = {h: i for i, h in enumerate(reversed(heads))}
    variant_color = {"wm": "#2a78d6", "clean": "#898781"}
    offset = {"wm": 0.16, "clean": -0.16}

    fig, ax = plt.subplots(figsize=(4.6, 0.46 * len(heads) + 1.2), layout="constrained")
    for variant, color in variant_color.items():
        sub_v = df[df["variant"] == variant]
        for head in heads:
            sub = sub_v[sub_v["head"] == head]
            if sub.empty:
                continue
            y = ypos[head] + offset[variant]
            per_run = sub.groupby("run")["wm_mass_frac"].mean()
            ax.plot(
                per_run.to_numpy(),
                np.full(len(per_run), y),
                "o",
                ms=3.5,
                color=color,
                alpha=0.45,
                mew=0,
            )
            ax.errorbar(
                sub["wm_mass_frac"].mean(),
                y,
                xerr=sub["wm_mass_frac"].std(),
                fmt="o",
                ms=6,
                color=color,
                capsize=2.5,
                elinewidth=1.4,
                zorder=3,
                label=variant if head == heads[0] else None,
            )
    ax.set_yticks(list(ypos.values()))
    ax.set_yticklabels(list(ypos.keys()), fontsize=8)
    ax.set_xlim(left=0)
    _style_ax(ax, grid_axis="x")
    ax.set_xlabel("fraction of |attribution| in watermark box", fontsize=8, color=INK_2)
    ax.legend(
        fontsize=8,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        labelcolor=INK_2,
    )
    ax.set_title(
        "Watermark focus (small dots: run means; marker: mean ± std;\n"
        "rand row = chance level)",
        fontsize=10,
        color=INK,
    )
    _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def plot_all_explanations(files_dir: Path) -> None:
    """Render every explanation figure whose inputs exist under files_dir."""
    out = files_dir / "explanations"
    plot_heatmap_similarity(files_dir, out / "heatmap_similarity.png")
    plot_faithfulness_curves(files_dir, out / "faithfulness_curves.png")
    plot_faithfulness_auc(files_dir, out / "faithfulness_auc.png")
    plot_watermark_focus(files_dir, out / "watermark_focus.png")
    plt.close("all")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--files-dir",
        type=Path,
        required=True,
        help="Experiment config dir, e.g. ckpts/mlp/zero_vs_one/vary_data_fix_models",
    )
    args = parser.parse_args()
    plot_all_explanations(args.files_dir)


if __name__ == "__main__":
    main()
