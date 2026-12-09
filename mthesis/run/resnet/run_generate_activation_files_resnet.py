"""ResNet pipeline stage 1 (see apptainer/run_pipeline.slurm / mthesis.run.run_pipeline).
Generates activation files (2 for cv, 2 for A, 2 for val) and stores them in temp folder
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import h5py
import numpy as np
import torch
from loguru import logger
from PIL import Image
from torch import nn

from mthesis.config import Split
from mthesis.models.vision_models.resnet import (
    CUT_LAYER_BY_IDX,
    GARBAGE_TRUCK_WNID,
    TRUCK_CLASSES_WNID,
    Transform,
    load_resnet,
    load_vision_model_config,
    transform_input_size,
)
from mthesis.preprocess.apply_watermark import (
    build_watermark_token_masks,
    load_watermark,
    stamp_args,
)
from mthesis.preprocess.compute_activations import (
    extract_token_acts,
    sample_image_level_probe_set,
    sample_token_probe_set,
    token_grid_hw,
)
from mthesis.preprocess.load_images import list_class_image_paths
from mthesis.run.common.activations import split_h5
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.parameters import ResnetEvalStageParameters
from mthesis.run.common.stage import Stage
from mthesis.run.config import (
    CvClasses,
    ProbePool,
    activation_files,
    activations_dir,
    split_assignment,
)
from mthesis.utils.paths import get_git_root
from mthesis.utils.progress import track

# Batch size for the affine-map training DataLoader (source/target A activations).
AFFINE_BATCH_SIZE = 4096

# Default extra-maps config (cond/random/identity hyperparameters); see
# mthesis.models.affine_mappings.specs for the supported types.
DEFAULT_PARAMS = Path("params/resnet/vary_data_fix_models.json")
ACTIVATIONS_ROOT_RESNET = Path("/temp")
# Where both models are cut; baked into every activation/checkpoint path.
# Defaults -- main() overrides all three from cut_layer.
CUT_LAYER_SRC = 3
CUT_LAYER_TGT = 3
CUT_LAYER = CUT_LAYER_BY_IDX[CUT_LAYER_SRC]


# Shared cluster ImageNet mirror (cluster-only paths).
IMAGENET_TORCHVISION_ROOT = Path("/home/space/datasets/imagenet_torchvision/data")
IMAGENET_TRAIN_DATA = IMAGENET_TORCHVISION_ROOT / "train"  # one subfolder per WNID
IMAGENET_VAL_DATA = IMAGENET_TORCHVISION_ROOT / "val"  # one subfolder per WNID
IMAGENET_TEST_DATA = IMAGENET_TORCHVISION_ROOT / "test"  # flat, unlabeled JPEGs
VAL_GARBAGE_TRUCK_DATA = IMAGENET_VAL_DATA / GARBAGE_TRUCK_WNID

# Garbage-truck train images, manually filtered into with/without watermark
# (cluster-only).
CV_TRAIN_DATA = Path("data/images/ImageNet/imagenet_train/nologo/n03417042")

# Watermark stamping -- activation generation and explanations must stamp
# identically for the token masks to line up.
WATERMARK_PATH = (
    get_git_root()
    / "data"
    / "images"
    / "ImageNet"
    / "watermarks"
    / "watermark_garbagetruck.png"
)
WATERMARK_POSITION: Final = "center"
WATERMARK_OPACITY = 0.50
WATERMARK_SCALE = 0.90
WATERMARK_MARGIN = 0.00  # fraction of image width
WATERMARK_ARGS = stamp_args(
    scale=WATERMARK_SCALE,
    opacity=WATERMARK_OPACITY,
    position=WATERMARK_POSITION,
    margin=WATERMARK_MARGIN,
)

# Probe train/val/test split of CV_TRAIN_DATA -- the explanation stage
# reconstructs the held-out test images from this seed alone.
CV_SPLIT_SEED = 0

# Random concept-vector / affine-map baselines.
RANDOM_BASELINE_SEED = 0

# Per-node scratch where stage 1 writes its activation .h5 files
# (cluster-only; NOT shared across nodes -- all stages must run on one node).
ACTIVATIONS_ROOT = Path("/temp")

A_MAX_IMAGES_PER_CLASS = 5
A_SUBSAMPLE_SEED = 0

# Seeds (CV_SPLIT_SEED is shared with the explanation stage -> config.py)
A_SPLIT_SEED = 0  # ridge regression
VAL_SPLIT_SEED = 0  # tow truck cv

CHUNK_SIZE = 200

SPLIT_NAMES: tuple[Split, ...] = ("train", "val", "test")
CV_FOLDS = dict(enumerate(SPLIT_NAMES))

# The ImageNet-val garbage-truck images (VAL_GARBAGE_TRUCK_DATA) aren't used
# for training anything, so they're held out into val/test folds only (no
# train fold) -- reuses split_assignment's fold 0/1/2 convention with
# frac_train=0.0 so fold 0 stays empty and 1/2 map onto val/test evenly.
VAL_FOLDS: dict[int, Split] = {1: "val", 2: "test"}
VAL_SPLIT_FRAC_VAL = 0.5


def _subsample(paths: list[Path], max_n: int, seed: int) -> list[Path]:
    """At most ``max_n`` of ``paths``, seeded, in their original order."""
    if len(paths) <= max_n:
        return paths
    keep = sorted(np.random.default_rng(seed).permutation(len(paths))[:max_n])
    return [paths[i] for i in keep]


def _per_class_subsample_paths(root: Path, max_per_class: int, seed: int) -> list[Path]:
    """Every class subfolder of ``root``, each capped at ``max_per_class`` images.

    Lists class directories directly (rather than one recursive glob over the
    whole tree) and subsamples each independently with its own seeded rng, so
    every class contributes regardless of how many images the others have.
    """
    paths: list[Path] = []
    class_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    for class_idx, class_dir in enumerate(class_dirs):
        paths.extend(
            _subsample(
                list_class_image_paths(class_dir), max_per_class, seed + class_idx
            )
        )
    logger.info(
        f"A: {len(class_dirs)} classes, {len(paths)} images (<= {max_per_class}/class) from {root}"
    )
    return paths


def _truck_paths_and_split(
    garbage_truck_dir: Path,
    mirror: Path,
    cv_classes: CvClasses,
    split_of: Callable[[int], np.ndarray],
) -> tuple[list[Path], np.ndarray]:
    """Garbage-truck images, plus every other truck class under "trucks", with folds split per class.

    The garbage-truck images come first and keep exactly the folds a
    garbage-truck-only run gives them, so the explanation stage's held-out
    images (rebuilt from CV_SPLIT_SEED alone) stay held out under "trucks" too.
    Every other class comes unfiltered from ``mirror``, capped at the
    garbage-truck count so no class dominates.
    """
    groups = [list_class_image_paths(garbage_truck_dir)]
    if cv_classes == "trucks":
        n = len(groups[0])
        others = [w for _i, w in TRUCK_CLASSES_WNID.values() if w != GARBAGE_TRUCK_WNID]
        groups += [
            _subsample(list_class_image_paths(mirror / w), n, CV_SPLIT_SEED + i)
            for i, w in enumerate(others, start=1)
        ]
    for group in groups:
        if not group:
            raise FileNotFoundError(
                f"No images for {cv_classes!r} under {garbage_truck_dir} / {mirror}"
            )
    paths = [p for group in groups for p in group]
    return paths, np.concatenate([split_of(len(group)) for group in groups])


def cv_paths_and_split(cv_classes: CvClasses) -> tuple[list[Path], np.ndarray]:
    """Probe training images and their train/val/test folds."""
    return _truck_paths_and_split(
        CV_TRAIN_DATA,
        IMAGENET_TRAIN_DATA,
        cv_classes,
        lambda n: split_assignment(n, seed=CV_SPLIT_SEED),
    )


def val_paths_and_split(cv_classes: CvClasses) -> tuple[list[Path], np.ndarray]:
    """Held-out ImageNet-val eval images and their val/test folds."""
    return _truck_paths_and_split(
        VAL_GARBAGE_TRUCK_DATA,
        IMAGENET_VAL_DATA,
        cv_classes,
        lambda n: split_assignment(
            n, seed=VAL_SPLIT_SEED, frac_train=0.0, frac_val=VAL_SPLIT_FRAC_VAL
        ),
    )


def _probe_rows(
    model: nn.Module,
    transform: Transform,
    cut_idx: int,
    chunk_paths: list[Path],
    watermark: Image.Image,
    seed: int,
    clean_neg_frac: float,
    probe_pool: ProbePool = "coverage",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One chunk's probe rows: ``(img_idx, X, y)``.

    ``probe_pool`` picks which concept the two classes encode:

    * ``"coverage"`` -- the token-level concept. Positives are watermark-covered
      tokens of the stamped image; negatives are uncovered tokens of the same
      stamped image plus, for a ``clean_neg_frac`` share, tokens from random
      positions of the unstamped image.
    * ``"image"`` -- the image-level concept "this token comes from a
      watermarked image". Positives are random tokens of the stamped image,
      negatives random tokens of the clean one, so the two classes share a
      spatial distribution and only the watermark separates them.

    The clean forward pass is only run when the chosen pool actually needs it.
    """
    samples = [(p, True) for p in chunk_paths]
    tok_acts = extract_token_acts(
        model, transform, samples, watermark, [cut_idx], DEVICE, args=WATERMARK_ARGS
    )[cut_idx]

    grid_hw = token_grid_hw(tok_acts.shape[1])
    mask_pos = build_watermark_token_masks(
        samples, watermark, transform, grid_hw, args=WATERMARK_ARGS
    )
    if probe_pool == "image":
        img_idx, tok_idx, y, from_clean = sample_image_level_probe_set(
            mask_pos, seed=seed
        )
    else:
        img_idx, tok_idx, y, from_clean = sample_token_probe_set(
            mask_pos, ~mask_pos, seed=seed, clean_frac=clean_neg_frac
        )

    rows_img, rows_tok = torch.from_numpy(img_idx), torch.from_numpy(tok_idx)
    X = tok_acts[rows_img, rows_tok].numpy()
    if from_clean.any():
        tok_clean = extract_token_acts(
            model,
            transform,
            [(p, False) for p in chunk_paths],
            watermark,
            [cut_idx],
            DEVICE,
            args=WATERMARK_ARGS,
        )[cut_idx]
        sel = torch.from_numpy(np.flatnonzero(from_clean))
        X[from_clean] = tok_clean[rows_img[sel], rows_tok[sel]].numpy()
    return img_idx, X, y


def _generate_probe_h5(
    role: str,
    model: nn.Module,
    transform: Transform,
    cut_idx: int,
    image_paths: list[Path],
    watermark: Image.Image,
    out_path: Path,
    split_of_img: np.ndarray,
    folds: Mapping[int, Split],
    seed: int,
    clean_neg_frac: float = 0.0,
    probe_pool: ProbePool = "coverage",
) -> None:
    """Watermark-coverage token probe data: pos = covered tokens, neg = uncovered.

    ``split_of_img`` assigns each image a fold and ``folds`` names the split each
    fold is written to. ``clean_neg_frac`` moves that share of the negatives onto
    the clean copy of the covered positions; see :func:`_probe_rows`.
    """
    n = len(image_paths)
    attrs = {"clean_neg_frac": float(clean_neg_frac), "probe_pool": probe_pool}
    with split_h5(out_path, tuple(folds.values()), attrs) as writer:
        for start in track(range(0, n, CHUNK_SIZE), f"{out_path.name} chunks"):
            chunk_paths = image_paths[start : start + CHUNK_SIZE]
            img_idx, X, y = _probe_rows(
                model,
                transform,
                cut_idx,
                chunk_paths,
                watermark,
                seed=seed + start,
                clean_neg_frac=clean_neg_frac,
                probe_pool=probe_pool,
            )
            row_split = split_of_img[start + img_idx]
            for fold, split_name in folds.items():
                sel = row_split == fold
                writer.append(
                    split_name,
                    {
                        f"layer_{cut_idx}": X[sel].astype(np.float32),
                        "y": y[sel].astype(np.int64),
                    },
                )
            logger.info(
                f"[{role}] {out_path.name}: {min(start + CHUNK_SIZE, n)}/{n} images"
            )

    logger.info(f"Saved {out_path}")


def _a_h5_is_reusable(
    out_path: Path, cut_idx: int, model_name: str, input_size: int
) -> bool:
    """True when ``out_path`` already holds a complete A file for this config.

    The A activations are clean multi-class ImageNet tokens: they depend on the
    model, the cut layer and the image sampling, and on nothing about the probe
    pool. So a file left on this node by an earlier run of the same model pair
    can be reused instead of paying the ~5k-image extraction again.

    Reuse requires the ``complete`` marker, which :func:`_generate_a_h5` writes
    only after the last chunk -- a job killed mid-write leaves it unset and the
    file is rebuilt. A file that cannot be opened at all is treated the same way.
    """
    if not out_path.exists():
        return False
    expected = {
        "cut_idx": cut_idx,
        "max_per_class": A_MAX_IMAGES_PER_CLASS,
        "subsample_seed": A_SUBSAMPLE_SEED,
        "split_seed": A_SPLIT_SEED,
        # Row count per image = the token grid, so a file extracted at another
        # resolution has rows the other model's file cannot be paired with.
        # Files written before this attribute existed report -1 and rebuild.
        "input_size": input_size,
    }
    try:
        with h5py.File(out_path, "r") as f:
            if not f.attrs.get("complete", False):
                return False
            if str(f.attrs.get("model_name", "")) != model_name:
                return False
            if any(int(f.attrs.get(k, -1)) != v for k, v in expected.items()):
                return False
            return all(
                isinstance(group := f.get(split), h5py.Group)
                and f"layer_{cut_idx}" in group
                for split in SPLIT_NAMES
            )
    except OSError, KeyError, ValueError:
        return False  # truncated or corrupt -> rebuild


def _generate_a_h5(
    role: str,
    model: nn.Module,
    transform: Transform,
    cut_idx: int,
    image_paths: list[Path],
    watermark: Image.Image,
    out_path: Path,
    seed: int,
    input_size: int,
    model_name: str = "",
    force: bool = False,
) -> None:
    """Clean (unwatermarked) token activations, for affine-map fitting.

    Reuses a complete existing file for the same model/cut layer/sampling unless
    ``force``; see :func:`_a_h5_is_reusable`.
    """
    if not force and _a_h5_is_reusable(out_path, cut_idx, model_name, input_size):
        logger.info(f"[{role}] A: reusing {out_path} (force_regen_a=true to rebuild)")
        return
    if not image_paths:
        # Refuse to truncate a good file to nothing: reaching here with no
        # images means the ImageNet mirror is empty or unreachable.
        raise ValueError(
            f"No A images to extract for {role}; refusing to overwrite "
            f"{out_path}. Check {IMAGENET_TRAIN_DATA} is mounted."
        )

    n = len(image_paths)
    split_of_img = split_assignment(n, seed=seed)
    attrs = {
        "cut_idx": cut_idx,
        "model_name": model_name,
        "max_per_class": A_MAX_IMAGES_PER_CLASS,
        "subsample_seed": A_SUBSAMPLE_SEED,
        "split_seed": seed,
        "n_images": n,
        "input_size": input_size,
    }
    with split_h5(out_path, SPLIT_NAMES, attrs) as writer:
        for start in track(range(0, n, CHUNK_SIZE), f"{out_path.name} chunks"):
            chunk_paths = image_paths[start : start + CHUNK_SIZE]
            samples = [(p, False) for p in chunk_paths]
            tok_acts = extract_token_acts(
                model,
                transform,
                samples,
                watermark,
                [cut_idx],
                DEVICE,
                args=WATERMARK_ARGS,
            )[cut_idx]  # (chunk_n, H*W, C)

            chunk_n, n_tok, feat_dim = tok_acts.shape
            X = tok_acts.reshape(chunk_n * n_tok, feat_dim).numpy().astype(np.float32)
            row_split = np.repeat(split_of_img[start : start + chunk_n], n_tok)
            for split_idx, split_name in enumerate(SPLIT_NAMES):
                writer.append(
                    split_name, {f"layer_{cut_idx}": X[row_split == split_idx]}
                )

            logger.info(
                f"[{role}] {out_path.name}: {min(start + CHUNK_SIZE, n)}/{n} images"
            )

        # Written last: a job killed mid-extraction leaves this unset, so the
        # partial file is never mistaken for a reusable one.
        writer.attrs["complete"] = True

    logger.info(f"Saved {out_path}")


def a_activations(src_model: str, tgt_model: str, cut_idx: int) -> tuple[Path, Path]:
    """Return one pair's source and target A files, extracting any not on this node."""
    files = activation_files(
        activation_root=ACTIVATIONS_ROOT_RESNET,
        src_model=src_model,
        tgt_model=tgt_model,
        src_idx=cut_idx,
        tgt_idx=cut_idx,
    )
    files["source_A"].parent.mkdir(parents=True, exist_ok=True)
    image_paths = _per_class_subsample_paths(
        IMAGENET_TRAIN_DATA, A_MAX_IMAGES_PER_CLASS, seed=A_SUBSAMPLE_SEED
    )
    watermark = load_watermark(WATERMARK_PATH)
    for role, name in (("source", src_model), ("target", tgt_model)):
        model, transform = load_resnet(name, DEVICE)
        _generate_a_h5(
            role,
            model,
            transform,
            cut_idx,
            image_paths,
            watermark,
            files[f"{role}_A"],
            seed=A_SPLIT_SEED,
            input_size=transform_input_size(transform),
            model_name=name,
        )
    return files["source_A"], files["target_A"]


class GenerateActivationsResnetParameters(ResnetEvalStageParameters):
    force_regen_a: bool = False
    """Re-extract the affine-map (A) activations even when a complete file for this model pair and cut
    layer is already on this node. A does not depend on the probe pool, so it is reused by default."""


def main(params: GenerateActivationsResnetParameters) -> None:
    """ResNet pipeline stage 1: generate activation files."""
    # Resolve the "follow the training pool" defaults once, so the eval files
    # are written under exactly the spec the later stages will look them up by.
    eval_probe_pool = params.eval_probe_pool or params.probe_pool
    eval_clean_neg_frac = (
        params.clean_neg_frac
        if params.eval_clean_neg_frac is None
        else params.eval_clean_neg_frac
    )
    logger.info(
        f"probe pool: train={params.probe_pool} (clean_neg_frac={params.clean_neg_frac}), "
        f"eval={eval_probe_pool} (clean_neg_frac={eval_clean_neg_frac})"
    )

    global CUT_LAYER_SRC, CUT_LAYER_TGT, CUT_LAYER
    CUT_LAYER_SRC = CUT_LAYER_TGT = params.cut_layer
    CUT_LAYER = CUT_LAYER_BY_IDX[params.cut_layer]

    cfg = load_vision_model_config(params.vision_model)
    SOURCE_MODEL = cfg["source"]["model_name"]
    TARGET_MODEL = cfg["target"]["model_name"]
    logger.info(f"source model: {SOURCE_MODEL}, target model: {TARGET_MODEL}")

    # load pretrained Resnets
    models = {
        "source": load_resnet(SOURCE_MODEL, DEVICE),
        "target": load_resnet(TARGET_MODEL, DEVICE),
    }
    watermark = load_watermark(WATERMARK_PATH)
    cut_layer = {"source": CUT_LAYER_SRC, "target": CUT_LAYER_TGT}

    # Source and target rows are paired positionally everywhere downstream (the
    # A fit, the probe sets, the heatmaps), which only holds while both models
    # see the same image at the same resolution and so produce the same token
    # grid. load_resnet pins that (RESNET_INPUT_SIZE); check it rather than
    # trust it, because the mismatch otherwise surfaces an hour later as a row
    # count error in the affine loader.
    input_size = {
        role: transform_input_size(transform)
        for role, (_m, transform) in models.items()
    }
    if input_size["source"] != input_size["target"]:
        raise ValueError(
            f"source/target input size mismatch: {SOURCE_MODEL} runs at "
            f"{input_size['source']}px, {TARGET_MODEL} at {input_size['target']}px; "
            "their token grids cannot be paired."
        )

    # Scratch subfolder for this model pair's activations at the cut layers
    # (see config.py; keyed by model pair so a stale run from a different
    # vision_model can't get silently picked up here).
    out_dir = activations_dir(
        activation_root=ACTIVATIONS_ROOT_RESNET,
        src_model=SOURCE_MODEL,
        tgt_model=TARGET_MODEL,
        src_idx=CUT_LAYER_SRC,
        tgt_idx=CUT_LAYER_TGT,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    # Single source of truth for the file names the later stages look up
    # (clean_neg_frac suffixes the cv/val files there too).
    out_files = activation_files(
        activation_root=ACTIVATIONS_ROOT_RESNET,
        src_model=SOURCE_MODEL,
        tgt_model=TARGET_MODEL,
        src_idx=CUT_LAYER_SRC,
        tgt_idx=CUT_LAYER_TGT,
        clean_neg_frac=params.clean_neg_frac,
        probe_pool=params.probe_pool,
        cv_classes=params.cv_classes,
        eval_clean_neg_frac=eval_clean_neg_frac,
        eval_probe_pool=eval_probe_pool,
    )

    cv_paths, cv_split = cv_paths_and_split(params.cv_classes)
    logger.info(f"CV: {len(cv_paths)} images ({params.cv_classes})")

    # Only enumerate the ~5k A images when at least one model actually needs
    # them: listing 1000 class directories is wasted work on a node that
    # already holds both complete A files.
    a_model_names = {"source": SOURCE_MODEL, "target": TARGET_MODEL}
    a_reusable = {
        role: _a_h5_is_reusable(
            out_files[f"{role}_A"],
            cut_layer[role],
            a_model_names[role],
            input_size[role],
        )
        for role in models
    }
    if params.force_regen_a or not all(a_reusable.values()):
        a_paths = _per_class_subsample_paths(
            IMAGENET_TRAIN_DATA, A_MAX_IMAGES_PER_CLASS, seed=A_SUBSAMPLE_SEED
        )
    else:
        a_paths = []
        logger.info(
            "A: reusing existing activations for both models "
            "(force_regen_a=true to rebuild)"
        )

    val_paths, val_split = val_paths_and_split(params.cv_classes)
    logger.info(f"VAL: {len(val_paths)} images ({params.cv_classes})")

    for role, (model, transform) in models.items():
        idx = cut_layer[role]

        # File: Source/Target Activations for CV for cut layer CUT_LAYER_SRC/TGT
        _generate_probe_h5(
            role,
            model,
            transform,
            idx,
            cv_paths,
            watermark,
            out_files[f"{role}_cv"],
            split_of_img=cv_split,
            folds=CV_FOLDS,
            seed=CV_SPLIT_SEED,
            clean_neg_frac=params.clean_neg_frac,
            probe_pool=params.probe_pool,
        )

        # File: Source/Target Activations for A for cut layer CUT_LAYER_SRC/TGT
        # (clean multi-class tokens; clean_neg_frac does not apply).
        _generate_a_h5(
            role,
            model,
            transform,
            idx,
            a_paths,
            watermark,
            out_files[f"{role}_A"],
            seed=A_SPLIT_SEED,
            input_size=input_size[role],
            model_name=a_model_names[role],
            force=params.force_regen_a,
        )

        # Source/Target Activations for the ImageNet validation set
        _generate_probe_h5(
            role,
            model,
            transform,
            idx,
            val_paths,
            watermark,
            out_files[f"{role}_val"],
            split_of_img=val_split,
            folds=VAL_FOLDS,
            seed=VAL_SPLIT_SEED,
            clean_neg_frac=eval_clean_neg_frac,
            probe_pool=eval_probe_pool,
        )

    logger.info(f"Done. Activation files written to {out_dir}")


class GenerateActivationsResnetStage(Stage[GenerateActivationsResnetParameters]):
    def output_dir(self) -> Path:
        src_model, tgt_model = self.params.model_names()
        return activations_dir(
            activation_root=ACTIVATIONS_ROOT_RESNET,
            src_model=src_model,
            tgt_model=tgt_model,
            src_idx=self.params.cut_layer,
            tgt_idx=self.params.cut_layer,
        )

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(GenerateActivationsResnetStage)
