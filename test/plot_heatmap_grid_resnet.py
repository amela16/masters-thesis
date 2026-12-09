"""Heatmap grid per image: rows = concept heads, columns = input, IG, SHAP, LRP.

Reads the heatmaps.npz files the IG, SHAP and LRP stages saved for the a1 -> tv
pair of each ResNet size and draws one figure per (model, image, variant).
Same display post-processing as plot_ig_heatmaps_resnet.py.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from test.plot_ig_heatmaps_resnet import (
    ALPHA,
    CMAP,
    INK,
    MUTED,
    OUTSIDE_CROP,
    PCT,
    SIGMA,
    _draw_box,
    _gray,
    smooth_abs,
)

DEFAULT_ROOT = "ckpts/resnet/cleanneg1"
MAPS = "ls-ortho-cond1-cond5-cond10-cond30"
METHOD_DIRS = {
    "IG": f"explanations_{MAPS}",
    "SHAP": f"shap_{MAPS}",
    "LRP": f"lrp_{MAPS}",
}
MODELS = ["resnet18", "resnet34", "resnet50"]
MODEL_LABEL = {
    "resnet18": "ResNet-18",
    "resnet34": "ResNet-34",
    "resnet50": "ResNet-50",
}
VARIANTS = ["clean", "wm"]
VARIANT_LABEL = {"clean": "clean", "wm": "watermarked"}

# (head in npz, row label)
ROWS = [
    ("tgt", "target model\ntarget vector"),
    ("src", "source model\nsource vector"),
    ("identity", "target model\nsource vector"),
    ("fwd_ortho", "target model\ntransferred ($A_{ortho}$)"),
    ("rand", "target model\nrandom vector"),
]


def run_dir(root: str, model: str, layer: int) -> str:
    """Run dir of the a1 -> tv pair of one ResNet size."""
    return os.path.join(
        root, f"{model}.a1_in1k_{model}.tv_in1k_{layer}_{layer}_cleanneg1"
    )


def load_methods(
    root: str, model: str, layer: int, family: str
) -> dict[str, np.lib.npyio.NpzFile]:
    """heatmaps.npz per explainer; raises if one is missing."""
    base = run_dir(root, model, layer)
    return {
        method: np.load(os.path.join(base, sub, family, "heatmaps.npz"))
        for method, sub in METHOD_DIRS.items()
    }


def plot_grid(
    methods: dict[str, np.lib.npyio.NpzFile],
    index: int,
    title: str,
    save_path: str,
) -> None:
    """One figure: input image top left, one smoothed |attribution| per head and method."""
    ref = next(iter(methods.values()))
    image, box = ref["images"][index], ref["wm_boxes"][index]
    wm = ref["variants"][index] == "wm"
    gray = _gray(image)
    cmap = plt.get_cmap(CMAP).copy()
    cmap.set_bad(OUTSIDE_CROP)

    # Column 1 is an empty spacer that holds the row labels.
    ncols = 2 + len(methods)
    fig, axes = plt.subplots(
        len(ROWS),
        ncols,
        figsize=(1.75 * (ncols - 1) + 0.5, 1.75 * len(ROWS) + 0.9),
        gridspec_kw={
            "wspace": 0.06,
            "hspace": 0.06,
            "width_ratios": [1, 0.28] + [1] * len(methods),
        },
        squeeze=False,
    )
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax in [*axes[1:, 0], *axes[:, 1]]:
        ax.set_visible(False)

    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Image", color=INK, fontsize=10)
    if wm:
        _draw_box(axes[0, 0], box)

    for c, (method, data) in enumerate(methods.items(), start=2):
        axes[0, c].set_title(method, color=INK, fontsize=10)
        for r, (head, _) in enumerate(ROWS):
            ax = axes[r, c]
            sm, mask = smooth_abs(data[f"heatmap_{head}"][index], SIGMA)
            vmax = float(np.percentile(sm[mask], PCT)) if mask.any() else 1.0
            ax.imshow(gray, cmap="gray", vmin=0, vmax=1)
            ax.imshow(
                np.ma.masked_array(sm, ~mask),
                cmap=cmap,
                vmin=0,
                vmax=vmax or 1.0,
                alpha=np.where(mask, ALPHA, 1.0),
            )
            if wm:
                _draw_box(ax, box)

    for r, (_, label) in enumerate(ROWS):
        axes[r, 2].set_ylabel(label, color=INK, fontsize=8, labelpad=6)

    cbar = fig.colorbar(
        ScalarMappable(Normalize(0, 1), cmap),
        ax=axes[:, 2:].ravel().tolist(),
        orientation="horizontal",
        fraction=0.025,
        pad=0.02,
        aspect=40,
    )
    cbar.set_ticks([0, 1], labels=["0", f"p{PCT:g}"])
    cbar.ax.tick_params(labelsize=7, colors=MUTED, length=0)
    for spine in cbar.ax.spines.values():
        spine.set_visible(False)
    cbar.set_label("|attribution|, smoothed, scaled per panel", fontsize=7, color=MUTED)

    fig.suptitle(title, color=INK, fontsize=11, y=0.925)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Heatmap grid per image across IG, SHAP and LRP."
    )
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--layer", type=int, default=4, choices=[3, 4])
    parser.add_argument("--family", default="vmean", choices=["v", "vmean"])
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument(
        "--images", nargs="+", type=int, default=None, help="image ids (default: all)"
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="default: <root>/heatmap_grid_layer<L>_<family>",
    )
    parser.add_argument("--format", default="png", choices=["png", "pdf"])
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(
        args.root, f"heatmap_grid_layer{args.layer}_{args.family}"
    )
    os.makedirs(out_dir, exist_ok=True)

    n = 0
    for model in args.models:
        methods = load_methods(args.root, model, args.layer, args.family)
        ref = next(iter(methods.values()))
        for index, (img_id, variant) in enumerate(
            zip(ref["img_ids"], ref["variants"], strict=True)
        ):
            if variant not in args.variants or (
                args.images and img_id not in args.images
            ):
                continue
            plot_grid(
                methods,
                index,
                title=(
                    f"{MODEL_LABEL[model]}, layer {args.layer}, "
                    f"image {img_id} ({VARIANT_LABEL[variant]})"
                ),
                save_path=os.path.join(
                    out_dir, f"{model}_img{img_id}_{variant}.{args.format}"
                ),
            )
            n += 1
    print(f"{n} figures -> {out_dir}")


if __name__ == "__main__":
    main()
