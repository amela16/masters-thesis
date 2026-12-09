"""Re-plot the ResNet IG heatmaps from saved heatmaps.npz files.

Display-only post-processing of what run_explainmethods_resnet already saved
(the metrics are computed on the raw maps and are untouched):
  - |attribution| instead of the signed map (the sign is pixel-level noise),
  - Gaussian smoothing restricted to the model's center crop,
  - per-panel color limit at a percentile instead of the max (outliers),
  - overlay on a grayscale copy of the image, watermark box outlined,
  - pixels outside the center crop (never seen by the model) grayed out.

One figure per image: rows clean / wm, columns input + one panel per head.
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter

DEFAULT_ROOT = "ckpts/resnet/cleanneg1"
EXPL_DIR = "explanations_ls-ortho-cond1-cond5-cond10-cond30"
FAMILIES = ["v", "vmean"]
VARIANTS = ["clean", "wm"]
OUT_SUBDIR = "heatmaps_viz"

SIGMA = 4.0  # Gaussian smoothing in pixels of the 224 common frame
PCT = 99.0  # per-panel color limit percentile of the smoothed |attribution|
ALPHA = 0.65  # heatmap opacity over the grayscale image

CMAP = "magma"
BOX_COLOR = "#00d1ff"
OUTSIDE_CROP = (0.85, 0.85, 0.85, 0.9)
INK = "#0b0b0b"
MUTED = "#898781"


def smooth_abs(hm, sigma):
    """Smoothed |hm| and the crop mask (pixels the model actually saw).

    Pixels outside the center crop are exactly zero by construction
    (heatmap_to_common_frame pastes the crop into a zero canvas). The
    smoothing is a normalized convolution over the crop only, so the zero
    border does not bleed into the map.
    """
    mask = hm != 0
    a = np.abs(hm)
    if sigma <= 0:
        return a, mask
    num = gaussian_filter(a * mask, sigma)
    den = gaussian_filter(mask.astype(float), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        sm = np.where(mask, num / den, 0.0)
    return sm, mask


def _gray(image):
    return image.astype(float).mean(axis=-1) / 255.0


def _draw_box(ax, box):
    x0, y0, x1, y1 = box
    ax.add_patch(
        Rectangle(
            (x0 - 0.5, y0 - 0.5),
            x1 - x0,
            y1 - y0,
            fill=False,
            edgecolor=BOX_COLOR,
            linewidth=1.0,
        )
    )


def plot_image(data, heads, img_id, title, save_path, sigma, pct, alpha):
    ids, variants = data["img_ids"], data["variants"]
    rows = [np.flatnonzero((ids == img_id) & (variants == v)) for v in VARIANTS]
    rows = [(v, r[0]) for v, r in zip(VARIANTS, rows, strict=True) if len(r)]

    ncols = 1 + len(heads)
    fig, axes = plt.subplots(
        len(rows), ncols, figsize=(1.9 * ncols, 2.3 * len(rows)), squeeze=False
    )
    cmap = plt.get_cmap(CMAP).copy()
    cmap.set_bad(OUTSIDE_CROP)

    for r, (variant, i) in enumerate(rows):
        box = data["wm_boxes"][i]
        gray = _gray(data["images"][i])

        ax = axes[r, 0]
        ax.imshow(data["images"][i])
        ax.set_ylabel(variant, color=INK, fontsize=9)
        if variant == "wm":
            _draw_box(ax, box)

        for c, head in enumerate(heads, start=1):
            ax = axes[r, c]
            sm, mask = smooth_abs(data[f"heatmap_{head}"][i], sigma)
            vmax = float(np.percentile(sm[mask], pct)) if mask.any() else 1.0
            ax.imshow(gray, cmap="gray", vmin=0, vmax=1)
            ax.imshow(
                np.ma.masked_array(sm, ~mask),
                cmap=cmap,
                vmin=0,
                vmax=vmax or 1.0,
                alpha=np.where(mask, alpha, 1.0),
            )
            if variant == "wm":
                _draw_box(ax, box)
            if r == 0:
                ax.set_title(head, color=INK, fontsize=9)
            ax.set_xlabel(f"p{pct:g} |IG| = {vmax:.1e}", fontsize=6, color=MUTED)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.suptitle(title, color=INK, fontsize=10)
    fig.text(
        0.5,
        0.005,
        f"|IG| summed over RGB, Gaussian sigma={sigma:g}px, color limit at "
        f"p{pct:g} per panel; gray = outside the model's center crop",
        ha="center",
        fontsize=7,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_npz(npz_path, args):
    data = np.load(npz_path)
    available = [k[len("heatmap_") :] for k in data.files if k.startswith("heatmap_")]
    heads = [h for h in args.heads if h in available] if args.heads else available
    if not heads:
        print(f"skip {npz_path}: none of {args.heads} in {available}")
        return

    fam_dir = os.path.dirname(npz_path)
    out_dir = os.path.join(fam_dir, args.out_subdir)
    os.makedirs(out_dir, exist_ok=True)

    family = os.path.basename(fam_dir)
    run = os.path.basename(os.path.dirname(os.path.dirname(fam_dir)))
    img_ids = sorted(set(data["img_ids"].tolist()))
    if args.images is not None:
        img_ids = [i for i in img_ids if i in args.images]
    for img_id in img_ids:
        plot_image(
            data,
            heads,
            img_id,
            title=f"{run} [{family}] img {img_id}",
            save_path=os.path.join(out_dir, f"img{img_id}.png"),
            sigma=args.sigma,
            pct=args.pct,
            alpha=args.alpha,
        )
    print(f"{len(img_ids)} figures -> {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "npz",
        nargs="*",
        help="heatmaps.npz files; default: every run under --root/--expl-dir",
    )
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--expl-dir", default=EXPL_DIR)
    parser.add_argument("--families", nargs="+", default=FAMILIES)
    parser.add_argument(
        "--heads", nargs="+", default=None, help="subset/order of heads to show"
    )
    parser.add_argument(
        "--images", nargs="+", type=int, default=None, help="image ids to plot"
    )
    parser.add_argument("--sigma", type=float, default=SIGMA)
    parser.add_argument("--pct", type=float, default=PCT)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--out-subdir", default=OUT_SUBDIR)
    args = parser.parse_args()

    paths = args.npz or sorted(
        p
        for fam in args.families
        for p in glob.glob(
            os.path.join(args.root, "*", args.expl_dir, fam, "heatmaps.npz")
        )
    )
    if not paths:
        parser.error("no heatmaps.npz found")
    for path in paths:
        plot_npz(path, args)


if __name__ == "__main__":
    main()
