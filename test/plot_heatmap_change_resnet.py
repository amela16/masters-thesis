"""Heatmap change 1 - cos(steered, unsteered) against the steering strength alpha.

Reads <dir>/heatmaps.npz written by run_steered_heatmaps_resnet (rows clean / watermarked, column 0
unsteered, alphas signed: clean +alpha, watermarked -alpha along the unit direction) and writes
<dir>/heatmap_change.{csv,png}: one panel, s < 0 on watermarked and s >= 0 on clean images
(h + s u), mean +- SEM over images, one line per direction.

Usage:
    python -m test.plot_heatmap_change_resnet <explain_class_dir> [<explain_class_dir> ...]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DIRECTIONS = {
    "vmean_T": "#2a78d6",
    "vmean_fwd_ortho": "#eb6834",
    "vmean_fwd_ls": "#1baf7a",
    "v_T_random": "#8a8984",
}
METHOD_LABEL = {"lrp": "LRP", "ig": "IG", "shap": "SHAP"}


def heatmap_change(steered: np.ndarray, unsteered: np.ndarray) -> np.ndarray:
    """Row-wise 1 - cosine of two (n, d) arrays."""
    num = (steered * unsteered).sum(-1)
    den = np.linalg.norm(steered, axis=-1) * np.linalg.norm(unsteered, axis=-1)
    return 1.0 - num / (den + 1e-12)


def change_table(npz: np.lib.npyio.NpzFile) -> pd.DataFrame:
    """Mean and SEM of the heatmap change per (direction, variant, signed alpha)."""
    variants, alphas = npz["variants"], npz["alphas"]
    records = []
    for direction in DIRECTIONS:
        hm = npz[f"heatmap_{direction}"].reshape(*alphas.shape, -1)
        for variant in ("clean", "wm"):
            rows = variants == variant
            h, a = hm[rows], alphas[rows][0]
            for k, alpha in enumerate(a):
                change = heatmap_change(h[:, k], h[:, 0])
                records.append(
                    {
                        "direction": direction,
                        "variant": variant,
                        "alpha": float(alpha),
                        "n": len(change),
                        "hm_change": change.mean(),
                        "hm_change_sem": change.std(ddof=1) / np.sqrt(len(change)),
                    }
                )
    return pd.DataFrame(records)


def plot_change(df: pd.DataFrame, title: str, save_path: Path) -> None:
    """One panel: s < 0 on watermarked images (shaded), s >= 0 on clean images."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.axvspan(-1.05, 0, color="#52514e", alpha=0.07, lw=0)
    ax.axvline(0, color="#52514e", lw=0.8, ls=":")
    for x, text in ((0.25, "watermarked + s u"), (0.75, "clean + s u")):
        ax.text(
            x, 0.97, text, transform=ax.transAxes, ha="center", va="top", fontsize=9
        )
    side = ((df.variant == "wm") & (df.alpha < 0)) | (
        (df.variant == "clean") & (df.alpha >= 0)
    )
    for direction, color in DIRECTIONS.items():
        d = df[side & (df.direction == direction)].sort_values("alpha")
        ax.plot(
            d.alpha, d.hm_change, color=color, lw=2, marker="o", ms=5, label=direction
        )
        ax.fill_between(
            d.alpha,
            d.hm_change - d.hm_change_sem,
            d.hm_change + d.hm_change_sem,
            color=color,
            alpha=0.15,
            lw=0,
        )
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(bottom=-0.002, top=ax.get_ylim()[1] * 1.12)
    ax.set_xlabel("steering strength s (unit direction u)")
    ax.set_ylabel("1 − cos(steered, unsteered)")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="center right")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "dirs",
        nargs="+",
        type=Path,
        help="steered_heatmaps_<method>/<explain_class> dirs",
    )
    for d in parser.parse_args().dirs:
        with np.load(d / "heatmaps.npz") as npz:
            df = change_table(npz)
        method = d.parent.name.removeprefix("steered_heatmaps_")
        pair = d.parent.parent.name
        df.to_csv(d / "heatmap_change.csv", index=False)
        plot_change(
            df,
            f"{METHOD_LABEL.get(method, method)} heatmaps of the {d.name.replace('_', ' ')} logit"
            f"\n{pair} (n={int(df.n.iloc[0])} images, mean ± sem)",
            d / "heatmap_change.png",
        )
        print(f"wrote {d / 'heatmap_change.png'}")


if __name__ == "__main__":
    main()
