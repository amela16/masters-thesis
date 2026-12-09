"""Which concept vector points along the garbage-truck classifier row?

Reads the combined target and source CSVs of
``apptainer/resnet/fc_cosine_garbage_truck.slurm``
(``ckpts/resnet/fc_cosine/fc_cosine_garbage_truck[_source]_layer4_<pool>.csv``)
and draws two heatmaps per transform (fwd / geo):

  <prefix>_<mode>.png              all 1000 classes
    colour  = cos(vector, w_garbage_truck), diverging around 0
    text    = cosine and farther_from_90_rank: rank 10 means 9 classes are
              farther from 90 degrees than garbage truck
  <prefix>_subset_far90_<mode>.png  the five truck classes only
    colour  = subset_farther_from_90_rank (red = 1 ... blue = 5, same RdBu palette
              as the cosine plots): rank of garbage truck among the five truck
              classes (garbage/tow truck, fire engine, pickup, moving van) by
              |cos(vector, w_class)|; 1 = garbage truck is the truck class
              farthest from 90 degrees
    text    = cos(vector, w_garbage_truck) and that rank
  <prefix>_subset_rank_<mode>.png  the same five classes, ranked by signed cosine
    colour  = subset_rank; 1 = garbage truck is the most aligned truck class
    text    = cos(vector, w_garbage_truck), subset_rank, plus the most aligned
              truck class when it is not garbage truck

Both share the layout:
    rows    = concept vectors: source-native (v_S, vmean_S, against the SOURCE
              model's fc), target-native (v_T, vmean_T), the transferred probe
              and diff-of-means under every map, and the random control
    columns = ResNet source -> target pairs
    fc      = TARGET model's fc for every row except v_S / vmean_S

The subset plots need CSVs with the ``subset_rank`` column (rerun the slurm
job after 2026-09-18); without it only the cosine plots are written.

Run from the repo root::

    python test/plot_fc_cosine_garbage_truck.py
    python test/plot_fc_cosine_garbage_truck.py --csv <path> --source-csv <path> --out-prefix <prefix>
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

DEFAULT_CSV = "ckpts/resnet/fc_cosine/fc_cosine_garbage_truck_layer4_cleanneg1.csv"
DEFAULT_SOURCE_CSV = (
    "ckpts/resnet/fc_cosine/fc_cosine_garbage_truck_source_layer4_cleanneg1.csv"
)
MAPS = [
    "ortho",
    "ls",
    "cond1",
    "specfloor_f0p1_lam10",
]  # DEFAULT_MAPS in run_fc_cosine_garbage_truck.py
ARCHS = ["resnet18", "resnet34", "resnet50"]
N_TRUCKS = 5  # len(TRUCK_SUBSET_IDX) in mthesis/models/vision_models/resnet.py
TRUCK_NAMES = {
    569: "garbage",
    864: "tow",
    555: "fire eng.",
    717: "pickup",
    675: "moving van",
}


def short_ckpt(name):
    """'resnet18.a1_in1k' -> 'a1'."""
    return name.split(".", 1)[1].split("_", 1)[0]


def row_order(df, mode):
    maps = [m for m in MAPS if f"v_{mode}_{m}" in set(df.concept_vector)]
    rows = (
        ["v_S", "vmean_S", "v_T", "vmean_T"]
        + [f"v_{mode}_{m}" for m in maps]
        + [f"vmean_{mode}_{m}" for m in maps]
        + ["v_T_random"]
    )
    return rows, len(maps)


def col_order(df):
    pairs = df.drop_duplicates("vision_model")
    pairs = pairs[
        ~pairs.source_model.str.contains("a3") & ~pairs.target_model.str.contains("a3")
    ]
    pairs = pairs.assign(
        arch=pairs.vision_model.str.split("_").str[0],
        label=[
            f"{a}\n{short_ckpt(s)}→{short_ckpt(t)}"
            for a, s, t in zip(
                pairs.vision_model.str.split("_").str[0],
                pairs.source_model,
                pairs.target_model,
                strict=False,
            )
        ],
    )
    pairs["arch_idx"] = pairs.arch.map({a: i for i, a in enumerate(ARCHS)})
    pairs = pairs.sort_values(["arch_idx", "vision_model"])
    return list(pairs.vision_model), list(pairs.label)


def plot_cosine(df, mode, out, lim):
    """All 1000 classes: colour = cosine, text = cosine and farther_from_90_rank."""
    rows, n_maps = row_order(df, mode)
    cols, col_labels = col_order(df)
    cos = df.pivot(
        index="concept_vector", columns="vision_model", values="cos_sim"
    ).reindex(index=rows, columns=cols)
    rank = df.pivot(
        index="concept_vector", columns="vision_model", values="farther_from_90_rank"
    ).reindex(index=rows, columns=cols)

    fig, ax = plt.subplots(
        figsize=(1.35 * len(cols) + 2.2, 0.42 * len(rows) + 1.6), layout="constrained"
    )
    im = ax.imshow(cos.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")

    for i in range(len(rows)):
        for j in range(len(cols)):
            c, r = cos.to_numpy()[i, j], rank.to_numpy()[i, j]
            if np.isnan(c):
                ax.text(j, i, "–", ha="center", va="center", color="0.5")
                continue
            ink = "white" if abs(c) > 0.6 * lim else "black"
            weight = "bold" if r == 1 else "normal"
            ax.text(
                j,
                i,
                f"{c:+.3f}  #{int(r)}",
                ha="center",
                va="center",
                fontsize=8,
                color=ink,
                fontweight=weight,
            )

    # Group separators: source-native | target-native | probe | diff-of-means | control.
    for y in (2, 4, 4 + n_maps, 4 + 2 * n_maps):
        ax.axhline(y - 0.5, color="white", linewidth=3)
    for x in range(2, len(cols), 2):
        ax.axvline(x - 0.5, color="white", linewidth=3)

    ax.set_xticks(range(len(cols)), col_labels, fontsize=9)
    ax.set_yticks(range(len(rows)), rows, fontsize=9)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(
        r"cos($v$, $w_{\mathrm{garbage\ truck}}$)  (target fc; source fc for *_S)"
    )
    ax.set_title(
        r"cos($v$, $w_{\mathrm{garbage\ truck}}$) across maps and models"
        f" ({mode})\n"
        "cell: cosine  #rank (rank − 1 classes are farther from 90° than garbage truck)",
        fontsize=10,
    )
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def plot_subset_rank(
    df, mode, out, rank_col, title, cell_note, cb_label, show_top=False
):
    """Truck classes only: colour and text = ``rank_col``.

    ``rank_col`` is either ``subset_farther_from_90_rank`` (rank 1 = the truck
    class whose fc row is farthest from 90 degrees to the vector, sign ignored)
    or ``subset_rank`` (rank 1 = the truck class most aligned with the vector,
    signed).  ``show_top`` adds the winning class name to cells where garbage
    truck is not rank 1; it is only meaningful for ``subset_rank`` because
    ``subset_most_aligned_class`` is the signed-cosine argmax.
    """
    rows, n_maps = row_order(df, mode)
    cols, col_labels = col_order(df)

    def grid(col):
        return (
            df.pivot(index="concept_vector", columns="vision_model", values=col)
            .reindex(index=rows, columns=cols)
            .to_numpy(dtype=float)
        )

    rank, top, cos = grid(rank_col), grid("subset_most_aligned_class"), grid("cos_sim")

    fig, ax = plt.subplots(
        figsize=(1.35 * len(cols) + 2.2, 0.42 * len(rows) + 1.6), layout="constrained"
    )
    # Same RdBu_r family as the cosine plots: rank 1 is red like a high positive
    # cosine, the middle rank is white, rank 5 is blue.
    cmap = ListedColormap(plt.get_cmap("RdBu")(np.linspace(0.15, 0.85, N_TRUCKS)))
    im = ax.imshow(rank, cmap=cmap, vmin=0.5, vmax=N_TRUCKS + 0.5, aspect="auto")

    for i in range(len(rows)):
        for j in range(len(cols)):
            r, c = rank[i, j], cos[i, j]
            if np.isnan(r):
                ax.text(j, i, "–", ha="center", va="center", color="0.5")
                continue
            r = int(r)
            label = f"{c:+.3f}\n#{r}"
            if show_top and r != 1:
                label += f" ({TRUCK_NAMES.get(int(top[i, j]), int(top[i, j]))})"
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if r == 1 else "black",
                fontweight="bold" if r == 1 else "normal",
            )

    # Group separators: source-native | target-native | probe | diff-of-means | control.
    for y in (2, 4, 4 + n_maps, 4 + 2 * n_maps):
        ax.axhline(y - 0.5, color="white", linewidth=3)
    for x in range(2, len(cols), 2):
        ax.axvline(x - 0.5, color="white", linewidth=3)

    ax.set_xticks(range(len(cols)), col_labels, fontsize=9)
    ax.set_yticks(range(len(rows)), rows, fontsize=9)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=range(1, N_TRUCKS + 1))
    cb.set_label(cb_label)
    ax.set_title(f"{title} ({mode})\n{cell_note}", fontsize=10)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--source-csv", default=DEFAULT_SOURCE_CSV)
    ap.add_argument("--out-prefix", default="fc_cosine_garbage_truck")
    args = ap.parse_args()

    df = pd.concat(
        [pd.read_csv(args.csv), pd.read_csv(args.source_csv)], ignore_index=True
    )
    lim = df.cos_sim.abs().max()  # shared colour scale so fwd and geo compare
    for mode in ("fwd", "geo"):
        plot_cosine(df, mode, f"{args.out_prefix}_{mode}.png", lim)
        if "subset_rank" in df:
            plot_subset_rank(
                df,
                mode,
                f"{args.out_prefix}_subset_far90_{mode}.png",
                rank_col="subset_farther_from_90_rank",
                title="Most far from 90° among the 5 truck fc rows",
                cell_note=(
                    "cell: cos($v$, $w_{\\mathrm{garbage\\ truck}}$)  #rank"
                    "  (rank 1 = garbage truck is the truck class farthest from 90°)"
                ),
                cb_label=(
                    "garbage-truck rank among 5 truck classes by |cos|\n"
                    "(target fc; source fc for *_S)"
                ),
            )
            plot_subset_rank(
                df,
                mode,
                f"{args.out_prefix}_subset_rank_{mode}.png",
                rank_col="subset_rank",
                title="Most aligned with the $W[\\mathrm{garbage\\ truck}]$ direction",
                cell_note=(
                    "cell: cos($v$, $w_{\\mathrm{garbage\\ truck}}$)  #rank"
                    "  (most aligned truck class if not garbage truck)"
                ),
                cb_label=(
                    "garbage-truck rank among 5 truck classes by signed cos\n"
                    "(target fc; source fc for *_S)"
                ),
                show_top=True,
            )
    if "subset_rank" not in df:
        print(
            "CSV has no subset_rank column -- rerun "
            "apptainer/resnet/fc_cosine_garbage_truck.slurm for the truck-subset plots."
        )


if __name__ == "__main__":
    main()
