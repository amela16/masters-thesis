"""Standalone token-level watermark probe dataset (one ``.h5`` per model).

Builds the binary-probe dataset from the clean garbage-truck TRAIN images
(``data/images/ImageNet/imagenet_train/nologo/n03417042``):

1. stamp the watermark on every image (the positive image set),
2. extract the cut-layer spatial tokens of the watermarked images under both
   pretrained ResNets (:data:`SOURCE_MODEL` / :data:`TARGET_MODEL`),
3. label tokens -- positive = covered by the watermark under BOTH model
   transforms, negative pool = covered under NEITHER (the boundary ring where
   the two Resize+CenterCrop geometries disagree is never labelled); per image
   every positive token enters with label 1 and an equal number of tokens drawn
   uniformly (seeded) from the negative pool enters with label 0,
4. carve an image-level train/val/test split (no image's tokens leak across
   splits) and write one ``.h5`` per model.

This is the same construction :func:`~mthesis.preprocess.compute_activations
.generate_resnet_run` performs in-memory per run, materialised on disk once so
probes can be trained on it directly. The ``.h5`` keeps the shared run-file
schema (``<split>/layer_<L>``, ``<split>/y``) plus traceability extras:
``<split>/img_idx`` / ``<split>/tok_idx`` (indices into the watermarked image
list x token grid), root-level ``image_paths``, and the two coverage masks.

Run on the cluster with ``apptainer/resnet/generate_token_probe_dataset.slurm``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
from loguru import logger

from mthesis.models.vision_models.resnet import (
    CUT_LAYER_BY_IDX,
    GARBAGE_TRUCK_WNID,
    SOURCE_MODEL,
    TARGET_MODEL,
    load_resnet,
)
from mthesis.utils.paths import get_git_root

DEFAULT_OUT_DIR = Path("data/resnet/imagenet/activations")


def _write_h5(
    path: Path,
    cut_idx: int,
    X: torch.Tensor,
    y: np.ndarray,
    img_idx: np.ndarray,
    tok_idx: np.ndarray,
    splits: tuple[np.ndarray, np.ndarray, np.ndarray],
    image_paths: list[Path],
    mask_pos: np.ndarray,
    mask_neg: np.ndarray,
    attrs: dict,
) -> None:
    """One model's token probe dataset in the shared run-file schema + extras."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for key, val in attrs.items():
            f.attrs[key] = val
        f.create_dataset(
            "image_paths", data=np.array([str(p) for p in image_paths], dtype="S")
        )
        f.create_dataset("wm_mask_pos", data=mask_pos)
        f.create_dataset("wm_mask_neg", data=mask_neg)
        for split_name, idx in zip(("train", "val", "test"), splits, strict=False):
            group = f.create_group(split_name)
            group.create_dataset(
                f"layer_{cut_idx}", data=X[torch.as_tensor(idx)].numpy()
            )
            group.create_dataset("y", data=y[idx])
            group.create_dataset("img_idx", data=img_idx[idx])
            group.create_dataset("tok_idx", data=tok_idx[idx])


def generate_token_probe_dataset(
    cut_idx: int = 3,
    seed: int = 0,
    num_images: int | None = 1300,
    out_dir: Path | None = None,
    device: torch.device | None = None,
    batch_size: int = 32,
    image_paths: list[Path] | None = None,
) -> tuple[Path, Path]:
    """Write the token probe dataset for both models; returns the two paths.

    Args:
        cut_idx: cut-layer index (2/3/4 -> layer2/3/4, see CUT_LAYER_BY_IDX).
        seed: seeds the negative-token sampling and the image-level split.
        num_images: cap on garbage-truck images (``None`` -> all available).
        out_dir: output directory (default ``data/resnet/imagenet/activations``).
        device: torch device (default cuda if available).
        batch_size: images per forward pass.
        image_paths: override the image list (tests); default fetches the
            garbage-truck train class n03417042.
    """
    from mthesis.preprocess.apply_watermark import (
        build_watermark_token_masks,
        load_watermark,
        stamp_args,
        watermark_path,
    )
    from mthesis.preprocess.compute_activations import (
        extract_token_acts,
        sample_token_probe_set,
        token_grid_hw,
        token_probe_splits,
    )
    from mthesis.preprocess.load_images import garbage_truck_train_paths

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = get_git_root() / (out_dir or DEFAULT_OUT_DIR)
    if image_paths is None:
        image_paths = garbage_truck_train_paths(num_images)
    logger.info(
        f"[token-probe] {len(image_paths)} images, cut idx {cut_idx}, seed {seed}"
    )

    src_model, src_tf = load_resnet(SOURCE_MODEL, device)
    tgt_model, tgt_tf = load_resnet(TARGET_MODEL, device)
    watermark = load_watermark(watermark_path())

    # Cut-layer tokens of the WATERMARKED images (every image gets the stamp).
    wm_samples = [(p, True) for p in image_paths]
    tok_src = extract_token_acts(
        src_model, src_tf, wm_samples, watermark, [cut_idx], device, batch_size
    )[cut_idx]
    tok_tgt = extract_token_acts(
        tgt_model, tgt_tf, wm_samples, watermark, [cut_idx], device, batch_size
    )[cut_idx]

    # Coverage masks under each model's Resize+CenterCrop geometry; positives
    # need coverage under both, the negative pool coverage under neither.
    grid_hw = token_grid_hw(tok_src.shape[1])
    mask_src = build_watermark_token_masks(wm_samples, watermark, src_tf, grid_hw)
    mask_tgt = build_watermark_token_masks(wm_samples, watermark, tgt_tf, grid_hw)
    mask_pos = mask_src & mask_tgt
    mask_neg = ~(mask_src | mask_tgt)

    # Balanced token set + image-level split (same (image, token) picks index
    # both models' grids, so the source/target rows stay paired).
    # Watermarked tokens only (clean_frac=0), so from_clean is all-False here.
    img_idx, tok_idx, y, _ = sample_token_probe_set(mask_pos, mask_neg, seed)
    splits = token_probe_splits(img_idx, n_images=len(image_paths), seed=seed)

    args = stamp_args()
    attrs = {
        "wnid": GARBAGE_TRUCK_WNID,
        "cut_idx": cut_idx,
        "cut_layer": CUT_LAYER_BY_IDX[cut_idx],
        "grid_h": grid_hw[0],
        "grid_w": grid_hw[1],
        "seed": seed,
        "wm_scale": args.scale,
        "wm_opacity": args.opacity,
        "wm_position": args.position,
        "wm_margin": args.margin,
    }
    out = {}
    for name, model_name, tok in (
        ("source", SOURCE_MODEL, tok_src),
        ("target", TARGET_MODEL, tok_tgt),
    ):
        path = out_dir / f"token_probe_{name}_idx{cut_idx}_seed{seed}.h5"
        sel_img, sel_tok = torch.from_numpy(img_idx), torch.from_numpy(tok_idx)
        _write_h5(
            path,
            cut_idx,
            tok[sel_img, sel_tok],  # (M, C)
            y,
            img_idx,
            tok_idx,
            splits,
            image_paths,
            mask_pos,
            mask_neg,
            {**attrs, "model": model_name},
        )
        n_tr, n_va, n_te = (len(s) for s in splits)
        logger.info(
            f"[token-probe] wrote {path} "
            f"({n_tr}/{n_va}/{n_te} train/val/test tokens, "
            f"{int(y.sum())} pos / {int((y == 0).sum())} neg total)"
        )
        out[name] = path
    return out["source"], out["target"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Token-level watermark probe dataset (garbage-truck train imgs)."
    )
    parser.add_argument(
        "--cut-idx",
        type=int,
        default=3,
        choices=sorted(CUT_LAYER_BY_IDX),
        help="Cut-layer index (2/3/4 -> layer2/3/4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for negative-token sampling and the image-level split.",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=1300,
        help="Cap on garbage-truck train images (<=0 -> all available).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory, relative to the repo root.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    generate_token_probe_dataset(
        cut_idx=args.cut_idx,
        seed=args.seed,
        num_images=args.num_images if args.num_images > 0 else None,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
