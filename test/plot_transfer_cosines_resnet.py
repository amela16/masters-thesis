"""Bar plots of how close the forward-transferred concept vectors and their heatmaps land.

Per ResNet ckpt folder, for A in A_ortho, A_ls, A_random, A_identity (forward rule only):

  vector_cosines.png       cos(v_T, A v_S) and cos(vmean_T, A vmean_S), from cosine_sim.csv
  heatmap_cosines_<family>.png
                           per-pixel cos(heatmap of the reference head, heatmap of the stitched
                           A <family>_S head) for IG, GradientShap and LRP; references are the
                           target model with <family>_T and the source model with <family>_S;
                           mean +- 95% CI over images, clean and watermarked separately

The heatmaps come from <ckpt>/{explanations,shap,lrp}_<maps>/<family>/heatmaps.npz. A head
missing from every folder of a method (fwd_random unless A_random was explained) is drawn as
"not run". Everything is written to <ckpt>/transfer_cosines/ next to its CSV.

Usage:
    python -m test.plot_transfer_cosines_resnet <ckpt> [<ckpt> ...] [--family v|vmean]
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

# map label -> (cosine_sim.csv suffix, heatmaps.npz head names in lookup order).
# A = I transfers v_S unchanged, so the explain stages store it as the identity reference head.
MAPS = {
    "A_ortho": ("fwd_ortho", ["fwd_ortho"]),
    "A_ls": ("fwd_ls", ["fwd_ls"]),
    "A_random": ("fwd_random", ["fwd_random"]),
    "A_identity": ("fwd_identity", ["fwd_identity", "identity"]),
}
METHODS = {"ig": "explanations", "shap": "shap", "lrp": "lrp"}
METHOD_LABEL = {"ig": "IG", "shap": "GradientShap", "lrp": "LRP"}
REFS = {
    "tgt": "vs target model with {family}_T",
    "src": "vs source model with {family}_S",
}
VARIANTS = {"clean": "clean", "wm": "watermarked"}
FAMILIES = ["v", "vmean"]
PAIR_RE = re.compile(r"^(resnet\d+)\.(\w+?)_resnet\d+\.(\w+?)_(\d)_(\d)_")

SERIES = ["#2a78d6", "#eb6834"]
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
WIDTH = 0.38


def pair_label(ckpt: Path) -> str:
    """'resnet18 a1_in1k → tv_in1k, layer 3' from the ckpt folder name."""
    m = PAIR_RE.match(ckpt.name)
    if m is None:
        return ckpt.name
    arch, src, tgt, layer, _ = m.groups()
    return f"{arch} {src} → {tgt}, cut layer {layer}"


def vector_table(ckpt: Path) -> pd.DataFrame:
    """cos(<family>_T, <family>_fwd_<map>) for every family and map in cosine_sim.csv."""
    df = pd.read_csv(ckpt / "cosine_sim.csv")
    lookup = dict(
        zip(zip(df["vec1"], df["vec2"], strict=True), df["cosine_sim"], strict=True)
    )
    return pd.DataFrame(
        [
            {
                "family": family,
                "map": name,
                "cosine_sim": lookup.get((f"{family}_T", f"{family}_{suffix}"), np.nan),
            }
            for family in FAMILIES
            for name, (suffix, _) in MAPS.items()
        ]
    )


def row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-image cosine of two (n, H, W) heatmap stacks."""
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    return (a * b).sum(1) / (
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
    )


def heatmap_table(ckpt: Path, family: str) -> pd.DataFrame:
    """Mean and 95% CI of cos(reference, transferred head) per method, ref, map and variant.

    Each head is read from the first folder of its method that holds it, so a later explain run
    with more maps (e.g. random) fills the gaps without recomputing the others.
    """
    records = []
    for method, prefix in METHODS.items():
        npzs = [
            (path.parent.parent.name, np.load(path))
            for path in sorted(ckpt.glob(f"{prefix}_*/{family}/heatmaps.npz"))
        ]
        for name, (_, heads) in MAPS.items():
            found = next(
                (
                    (folder, z, h)
                    for h in heads
                    for folder, z in npzs
                    if f"heatmap_{h}" in z.files
                ),
                None,
            )
            for ref in REFS:
                for variant in VARIANTS:
                    rec = {
                        "method": method,
                        "ref": ref,
                        "map": name,
                        "variant": variant,
                    }
                    if found is None:
                        records.append({**rec, "n": 0, "mean": np.nan, "ci95": np.nan})
                        continue
                    folder, z, head = found
                    rows = z["variants"] == variant
                    cos = row_cosine(
                        z[f"heatmap_{ref}"][rows], z[f"heatmap_{head}"][rows]
                    )
                    records.append(
                        {
                            **rec,
                            "head": head,
                            "folder": folder,
                            "n": len(cos),
                            "mean": cos.mean(),
                            "ci95": 1.96 * cos.std(ddof=1) / np.sqrt(len(cos)),
                        }
                    )
    return pd.DataFrame(records)


def _style(ax: Axes) -> None:
    ax.axhline(0, color=BASELINE, linewidth=1, zorder=1)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _bars(
    ax: Axes,
    values: list[np.ndarray],
    errors: list[np.ndarray] | None,
    labels: list[str],
) -> None:
    """Grouped bars, one group per map, one bar per series; NaN bars are marked "not run"."""
    x = np.arange(len(MAPS))
    for k, (vals, label) in enumerate(zip(values, labels, strict=True)):
        pos = x + (k - (len(values) - 1) / 2) * WIDTH
        ax.bar(
            pos,
            np.nan_to_num(vals),
            WIDTH * 0.92,
            yerr=None if errors is None else np.nan_to_num(errors[k]),
            color=SERIES[k],
            ecolor=INK_2,
            error_kw={"elinewidth": 1, "capsize": 0},
            label=label,
            zorder=2,
        )
        for p in pos[np.isnan(vals)]:
            ax.text(
                p,
                0.02,
                "not run",
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=7,
                color=MUTED,
            )
    ax.set_xticks(x, list(MAPS))
    _style(ax)


def plot_vectors(df: pd.DataFrame, title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
    values = [
        df[df["family"] == f].set_index("map").loc[list(MAPS), "cosine_sim"].to_numpy()
        for f in FAMILIES
    ]
    _bars(ax, values, None, [f"cos({f}_T, A {f}_S)" for f in FAMILIES])
    ax.set_ylabel("cosine similarity", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    ax.set_title(
        f"Forward-transferred concept vectors vs native target vector\n{title}",
        color=INK,
        fontsize=10,
    )
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_heatmaps(df: pd.DataFrame, family: str, title: str, save_path: Path) -> None:
    fig, axes = plt.subplots(
        len(REFS),
        len(METHODS),
        figsize=(4.2 * len(METHODS), 3.4 * len(REFS)),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for r, (ref, ref_title) in enumerate(REFS.items()):
        for c, method in enumerate(METHODS):
            ax = axes[r, c]
            cell = df[(df["method"] == method) & (df["ref"] == ref)]
            pick = [
                cell[cell["variant"] == v].set_index("map").loc[list(MAPS)]
                for v in VARIANTS
            ]
            _bars(
                ax,
                [p["mean"].to_numpy() for p in pick],
                [p["ci95"].to_numpy() for p in pick],
                list(VARIANTS.values()),
            )
            ax.set_title(
                f"{METHOD_LABEL[method]}, {ref_title.format(family=family)}",
                color=INK,
                fontsize=9,
            )
        axes[r, 0].set_ylabel("heatmap cosine similarity", color=INK_2, fontsize=9)
    n = int(df["n"].max())
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=len(VARIANTS),
        frameon=False,
        fontsize=9,
        labelcolor=INK_2,
    )
    fig.suptitle(
        f"Heatmaps of the stitched A {family}_S head vs the reference heads, {title}\n"
        f"mean ± 95% CI over n={n} images per variant",
        color=INK,
        fontsize=11,
    )
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "ckpts",
        nargs="+",
        type=Path,
        help="ResNet ckpt folders, missing ones are skipped",
    )
    parser.add_argument(
        "--family",
        choices=FAMILIES,
        default="vmean",
        help="concept heads of the heatmap plot",
    )
    args = parser.parse_args()

    for ckpt in args.ckpts:
        if not (ckpt / "cosine_sim.csv").is_file():
            print(f"skipping {ckpt}: no cosine_sim.csv")
            continue
        out = ckpt / "transfer_cosines"
        out.mkdir(exist_ok=True)
        title = pair_label(ckpt)
        vectors = vector_table(ckpt)
        vectors.to_csv(out / "vector_cosines.csv", index=False)
        plot_vectors(vectors, title, out / "vector_cosines.png")
        heatmaps = heatmap_table(ckpt, args.family)
        heatmaps.to_csv(out / f"heatmap_cosines_{args.family}.csv", index=False)
        plot_heatmaps(
            heatmaps, args.family, title, out / f"heatmap_cosines_{args.family}.png"
        )
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
