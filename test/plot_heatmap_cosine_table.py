import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

DEFAULT_ROOT = "ckpts/resnet/cleanneg1"
EXPL_DIR = "explanations_ls-ortho-specfloor_f0p1_lam10-cond1_fwd"
DEFAULT_OUT = os.path.join(DEFAULT_ROOT, "heatmap_cosine_sims_table3_pooled.png")
FAMILIES = ["v", "vmean"]
VARIANTS = ["clean", "wm"]
METRIC = "cosine_sim_pooled"
# (pair in CSV, column label)
PAIRS = [
    ("src_vs_fwd_ortho", "transferred\northo"),
    ("src_vs_fwd_ls", "transferred\nls"),
    ("src_vs_fwd_cond1", "transferred\ncond1"),
    ("src_vs_fwd_specfloor_f0p1_lam10", "transferred\nspecfloor"),
    ("src_vs_tgt", "target vec\non target"),
    ("src_vs_rand", "random vec"),
]
TITLE = (
    "Cosine Sim (Source Vec on Source Model, Transferred Source Vec on Target Model)"
)


def _pair_label(run_dir):
    # resnet18.a1_in1k_resnet18.tv_in1k_4_4_cleanneg1 -> "resnet18  a1 -> tv"
    name = os.path.basename(run_dir)
    src, rest = name.split("_in1k_", 1)
    tgt = rest.split("_in1k_", 1)[0]
    arch, src_w = src.split(".")
    return f"{arch}  {src_w} → {tgt.split('.')[1]}"


def load(root):
    rows = []
    run_dirs = sorted(glob.glob(os.path.join(root, "resnet*_3_3_cleanneg1")))
    if not run_dirs:
        raise FileNotFoundError(f"no resnet*_3_3_cleanneg1 dirs under {root}")
    for run_dir in run_dirs:
        for family in FAMILIES:
            path = os.path.join(run_dir, EXPL_DIR, family, "heatmap_cosine_sims.csv")
            if not os.path.exists(path):
                print(f"missing {path}")
                continue
            df = pd.read_csv(path)
            df["model_pair"] = _pair_label(run_dir)
            rows.append(df)
    return pd.concat(rows, ignore_index=True)


def summarise(df):
    return (
        df.groupby(["family", "variant", "model_pair", "pair"])[METRIC]
        .agg(["mean", "std", "count"])
        .reset_index()
    )


def _cell_mean(cell):
    text = cell.get_text().get_text()
    return float(text.split(" ")[0]) if text != "-" else 0.0


def _render_table(ax, summary, family, variant, model_pairs, norm, cmap):
    sub = summary[(summary["family"] == family) & (summary["variant"] == variant)]
    cell_text, cell_colors = [], []
    for mp in model_pairs:
        text_row, color_row = [], []
        for pair, _ in PAIRS:
            hit = sub[(sub["model_pair"] == mp) & (sub["pair"] == pair)]
            if hit.empty:
                text_row.append("-")
                color_row.append("white")
                continue
            m, s = hit["mean"].iloc[0], hit["std"].iloc[0]
            text_row.append(f"{m:.3f} ± {s:.3f}")
            color_row.append(cmap(norm(m)))
        cell_text.append(text_row)
        cell_colors.append(color_row)

    ax.axis("off")
    table = ax.table(
        cellText=cell_text,
        cellColours=cell_colors,
        rowLabels=model_pairs,
        colLabels=[label for _, label in PAIRS],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_height(cell.get_height() * 1.6)
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#e6e6e6")
        elif c == -1:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#f2f2f2")
        elif abs(norm(_cell_mean(cell)) - 0.5) > 0.35:
            cell.get_text().set_color("white")
    n = int(sub["count"].max()) if not sub.empty else 0
    ax.set_title(f"{family} -- {variant} images (n={n} per cell)", fontsize=11, pad=4)


def plot(summary, out):
    model_pairs = sorted(summary["model_pair"].unique())
    lim = float(np.nanmax(np.abs(summary["mean"]))) or 1.0
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
    cmap = plt.get_cmap("RdBu_r")

    combos = [(f, v) for f in FAMILIES for v in VARIANTS]
    fig, axes = plt.subplots(
        len(combos), 1, figsize=(13, 3.6 * len(combos)), layout="constrained"
    )
    for ax, (family, variant) in zip(np.atleast_1d(axes), combos, strict=False):
        _render_table(ax, summary, family, variant, model_pairs, norm, cmap)
    fig.suptitle(TITLE, fontsize=13, weight="bold")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    summary = summarise(load(args.root))
    csv_out = os.path.splitext(args.out)[0] + ".csv"
    summary.to_csv(csv_out, index=False)
    print(f"wrote {csv_out}")
    plot(summary, args.out)


if __name__ == "__main__":
    main()
