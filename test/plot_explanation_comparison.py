"""Resding computed explanation metrics and plotting them"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MAP_ORDER = ["ortho", "ls", "cond", "specfloor", "random"]

MAP_COLORS = {
    "ortho": "#1769E0",
    "ls": "#E9A700",
    "cond": "#3FAE49",
    "specfloor": "#B24C9E",
    "random": "#8A8F98",
}

MLP_CONFIGS = [
    ("ckpts/mlp/mlp_64_32_16_robustness_mlp_64_32_16_robustness", "zero_vs_one"),
    ("ckpts/mlp/mlp_64_32_16_robustness_mlp_64_32_16_robustness", "loop_vs_noloop"),
    ("ckpts/mlp/mlp_128_64_32_mlp_128_64_32", "zero_vs_one"),
    ("ckpts/mlp/mlp_128_64_32_mlp_128_64_32", "loop_vs_noloop"),
    ("ckpts/mlp/mlp_256_128_64_robustness_mlp_256_128_64_robustness", "zero_vs_one"),
    ("ckpts/mlp/mlp_256_128_64_robustness_mlp_256_128_64_robustness", "loop_vs_noloop"),
]

RESNET_CONFIGS = [
    "ckpts/resnet/resnet18.a1_in1k_resnet18.tv_in1k_3_3",
    "ckpts/resnet/resnet18.tv_in1k_resnet18.a1_in1k_3_3",
    "ckpts/resnet/resnet34.a1_in1k_resnet34.tv_in1k_3_3",
    "ckpts/resnet/resnet50.a1_in1k_resnet50.tv_in1k_3_3",
]

REF_COLOR = "#8A8F98"


# -------------------------------------------------------------------------
# MLP loaders
# -------------------------------------------------------------------------


def load_mlp_heatmap_cosine():
    """Collect all MLP heatmap cosine-similarity measurements"""
    rows = []
    for base_dir, experiment in MLP_CONFIGS:
        cfg_dir = os.path.join(base_dir, experiment, "vary_data_fix_models")
        config_name = f"{os.path.basename(base_dir)}/{experiment}"
        path = os.path.join(cfg_dir, "explanations", "heatmap_cosine_sims_all_runs.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        for map_type in MAP_ORDER:
            match = df[df["pair"] == f"src_vs_fwd_{map_type}"]
            for value in match["cosine_sim"]:
                rows.append(
                    {"config": config_name, "map_type": map_type, "value": value}
                )
    return pd.DataFrame(rows)


def load_mlp_faithfulness():
    rows = []
    for base_dir, experiment in MLP_CONFIGS:
        cfg_dir = os.path.join(base_dir, experiment, "vary_data_fix_models")
        config_name = f"{os.path.basename(base_dir)}/{experiment}"
        path = os.path.join(cfg_dir, "explanations", "faithfulness_all_runs.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        for map_type in MAP_ORDER:
            match = df[df["head"] == f"fwd_{map_type}"]
            for value in match["deletion_auc"]:
                rows.append(
                    {"config": config_name, "map_type": map_type, "value": value}
                )
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------
# ResNet loaders
# -------------------------------------------------------------------------


def load_resnet_heatmap_cosine(pooled=False):
    col = "cosine_sim_pooled" if pooled else "cosine_sim"
    rows = []
    for cfg_dir in RESNET_CONFIGS:
        config_name = os.path.basename(cfg_dir)
        path = os.path.join(cfg_dir, "explanations", "v", "heatmap_cosine_sims.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        df = df[df["family"] == "v"]
        df = df[df["variant"] == "clean"]
        for map_type in MAP_ORDER:
            match = df[df["pair"] == f"src_vs_fwd_{map_type}"]
            for value in match[col]:
                rows.append(
                    {"config": config_name, "map_type": map_type, "value": value}
                )
    return pd.DataFrame(rows)


def load_resnet_watermark_focus():
    rows = []
    ref_rows = []
    for cfg_dir in RESNET_CONFIGS:
        config_name = os.path.basename(cfg_dir)
        path = os.path.join(cfg_dir, "explanations", "v", "watermark_focus.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        df = df[(df["family"] == "v") & (df["variant"] == "wm")]
        for map_type in MAP_ORDER:
            match = df[df["head"] == f"fwd_{map_type}"]
            for value in match["wm_mass_frac"]:
                rows.append(
                    {"config": config_name, "map_type": map_type, "value": value}
                )
        for ref_head in ["src", "tgt", "rand"]:
            match = df[df["head"] == ref_head]
            for value in match["wm_mass_frac"]:
                ref_rows.append(
                    {"config": config_name, "ref": ref_head, "value": value}
                )
    return pd.DataFrame(rows), pd.DataFrame(ref_rows)


def load_resnet_faithfulness():
    rows = []
    for cfg_dir in RESNET_CONFIGS:
        config_name = os.path.basename(cfg_dir)
        path = os.path.join(cfg_dir, "explanations", "v", "faithfulness.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        df = df[
            (df["family"] == "v") & (df["variant"] == "clean") & (df["order"] == "morf")
        ]
        for map_type in MAP_ORDER:
            match = df[df["head"] == f"fwd_{map_type}"]
            for value in match["deletion_auc"]:
                rows.append(
                    {"config": config_name, "map_type": map_type, "value": value}
                )
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------
# Plotting helpers
# -------------------------------------------------------------------------


def _maps_present(*dfs):
    present = set()
    for df in dfs:
        if not df.empty:
            present |= set(df["map_type"].unique())
    return [m for m in MAP_ORDER if m in present]


def _iqr_err(series, center):
    lo = center - series.quantile(0.25)
    hi = series.quantile(0.75) - center
    return [max(lo, 0.0), max(hi, 0.0)]


def _grouped_bar(ax, mlp_df, resnet_df, ylabel, title, use_median=False):
    maps_present = _maps_present(mlp_df, resnet_df)

    x = np.arange(len(maps_present))
    width = 0.36

    mlp_means, mlp_err = [], [[], []]
    resnet_means, resnet_err = [], [[], []]

    for m in maps_present:
        for df, means, err in (
            (mlp_df, mlp_means, mlp_err),
            (resnet_df, resnet_means, resnet_err),
        ):
            vals = (
                df.loc[df["map_type"] == m, "value"]
                if not df.empty
                else pd.Series(dtype=float)
            )
            if vals.empty:
                means.append(np.nan)
                err[0].append(0.0)
                err[1].append(0.0)
                continue
            center = vals.median() if use_median else vals.mean()
            means.append(center)
            if use_median:
                lo, hi = _iqr_err(vals, center)
            else:
                lo = hi = vals.std()
            err[0].append(lo)
            err[1].append(hi)

    ax.bar(
        x - width / 2,
        mlp_means,
        width,
        yerr=mlp_err,
        capsize=3,
        color="#1769E0",
        label="MLP",
        zorder=3,
    )
    ax.bar(
        x + width / 2,
        resnet_means,
        width,
        yerr=resnet_err,
        capsize=3,
        color="#E9A700",
        label="ResNet",
        zorder=3,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(maps_present)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.axhline(0, color="0.7", linewidth=0.8, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="0.9", linewidth=0.8, zorder=0)


def _single_arch_bar(ax, df, ylabel, title, ref_df=None):
    maps_present = _maps_present(df)
    stats = df.groupby("map_type")["value"].agg(["mean", "std"])

    x = np.arange(len(maps_present))
    means = [stats.loc[m, "mean"] for m in maps_present]
    stds = [stats.loc[m, "std"] for m in maps_present]
    colors = [MAP_COLORS[m] for m in maps_present]

    ax.bar(x, means, 0.6, yerr=stds, capsize=3, color=colors, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(maps_present)

    if ref_df is not None and not ref_df.empty:
        ref_stats = ref_df.groupby("ref")["value"].mean()
        for ref_name, ref_style in [("src", "-"), ("tgt", "--"), ("rand", ":")]:
            if ref_name in ref_stats.index:
                ax.axhline(
                    ref_stats[ref_name],
                    color=REF_COLOR,
                    linestyle=ref_style,
                    linewidth=1.2,
                    zorder=2,
                    label=f"{ref_name} ref ({ref_stats[ref_name]:.2f})",
                )
        ax.legend(frameon=False, fontsize=8, loc="upper right")

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.axhline(0, color="0.7", linewidth=0.8, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="0.9", linewidth=0.8, zorder=0)


def plot_explanation_comparison(save_path=None):
    mlp_heatmap_cos = load_mlp_heatmap_cosine()
    resnet_heatmap_cos = load_resnet_heatmap_cosine(pooled=False)
    resnet_heatmap_cos_pooled = load_resnet_heatmap_cosine(pooled=True)
    resnet_wm_focus, resnet_wm_ref = load_resnet_watermark_focus()
    mlp_faith = load_mlp_faithfulness()
    resnet_faith = load_resnet_faithfulness()

    fig, axes = plt.subplots(2, 2, figsize=(13, 11), layout="constrained")

    _grouped_bar(
        axes[0, 0],
        mlp_heatmap_cos,
        resnet_heatmap_cos,
        ylabel="cosine(src heatmap, fwd heatmap)",
        title="A: Per-pixel heatmap cosine (src vs $v_{fwd}$)",
    )
    axes[0, 0].set_ylim(-0.3, 1.0)

    _single_arch_bar(
        axes[0, 1],
        resnet_heatmap_cos_pooled,
        ylabel="channel-pooled cosine",
        title="B: ResNet-only -- channel-pooled heatmap cosine",
    )

    _single_arch_bar(
        axes[1, 0],
        resnet_wm_focus,
        ylabel="fraction of |IG| mass in watermark box",
        title="C: ResNet-only -- watermark-focus mass fraction (wm images)",
        ref_df=resnet_wm_ref,
    )

    _grouped_bar(
        axes[1, 1],
        mlp_faith,
        resnet_faith,
        ylabel="MoRF deletion AUC (median, IQR whiskers)",
        title="D: Faithfulness -- deletion AUC (lower = more faithful)",
        use_median=True,
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.035),
    )

    fig.suptitle(
        "MLP vs ResNet explanation (IG) quality by transformation",
        y=1.08,
        fontsize=13,
        fontweight="bold",
    )

    fig.text(
        0.5,
        -0.04,
        "A: ResNet bars are near-zero for every pair incl. src-vs-tgt -- known dead metric at 224px scale, not a real MLP>ResNet gap.\n"
        "B: weak but real ResNet signal; no MLP analogue (IG maps have no channel axis to pool over).\n"
        "C: dashed/dotted lines are src / tgt / rand reference levels (mean over configs+images), not transformations.\n"
        "D: per-image deletion AUC has heavy-tailed outliers for degenerate heads (fwd_random, rand) -- median/IQR "
        "avoids the mean/std blow-up seen in faithfulness_summary.csv.",
        ha="center",
        va="top",
        fontsize=8,
        color="0.35",
    )

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, axes


def main():
    plot_explanation_comparison(save_path="mlp_resnet_explanation_comparison.png")


if __name__ == "__main__":
    main()
