"""Image sources for the two experiments.

Two entry points, one per architecture's dataset:

* :func:`get_mnist_loaders` -- MNIST train/val/test ``DataLoader``s for the MLP
  experiment, optionally stamping the CleverHans square on positive-class
  images (the "loop"/artifact side).
* :func:`load_imagenet_class_images` -- local image paths for one ImageNet-1k
  class (default: the garbage-truck **train** split), downloading them from the
  Hugging Face Hub on first use for the ResNet experiment.
"""

from __future__ import annotations

import getpass
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from datasets import Image, load_dataset
from loguru import logger
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms

from mthesis.config import Params
from mthesis.models.affine_mappings.specs import A_FIT_MAX_IMAGES, AFitSpec
from mthesis.models.vision_models.resnet import (
    GARBAGE_TRUCK_IDX,
    GARBAGE_TRUCK_WNID,
    TOW_TRUCK_IDX,
    TOW_TRUCK_WNID,
)
from mthesis.utils.paths import get_git_root

# Split names of the imagenet-1k dataset on the Hugging Face Hub.
HubSplit = Literal["train", "validation"]

# ---------------------------------------------------------------------------
# MNIST (MLP experiment)
# ---------------------------------------------------------------------------


def add_artifact(img_tensor: torch.Tensor) -> torch.Tensor:
    """Stamp a 4x4 white square in the bottom-right corner (CleverHans artifact)."""
    img = img_tensor.clone()
    img[:, -4:, -4:] = 1.0
    return img


class ArtifactDataset(Dataset):
    """Wraps a split and stamps the artifact on positive-class samples on read."""

    def __init__(
        self,
        subset: Subset | Sequence[tuple[torch.Tensor, int]],
        pos_labels: set,
        apply_artifact: bool = False,
    ) -> None:
        self.subset = subset
        self.pos_labels = pos_labels
        self.apply_artifact = apply_artifact

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img, label = self.subset[idx]  # type: ignore[index]
        if self.apply_artifact and label in self.pos_labels:
            img = add_artifact(img)
        return img, label


def get_mnist_loaders(
    params: Params,
    seed: int = 42,
    data_path: Path | None = None,
    train_loader_shuffle: bool = True,
    artifact: bool = False,
    batch_size: int = 128,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """MNIST (train, val, test) loaders restricted to the experiment's model digits.

    Args:
        params: :class:`~mthesis.utils.params_io.Params`; only its ``experiment``
            (``model_digits`` filter, ``pos`` for the artifact) is used here.
        seed: seed for the deterministic 90/10 train/val split.
        data_path: MNIST download/cache dir (default ``<repo>/data/images``).
        train_loader_shuffle: shuffle the train loader (False when dumping
            activations so source/target rows stay aligned).
        artifact: stamp the CleverHans square on positive-class images.
        batch_size: loader batch size.
    """
    data_path = data_path or (get_git_root() / "data" / "images")
    label_filter = params.experiment.model_digits
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    full_train = datasets.MNIST(
        root=data_path, train=True, download=True, transform=transform
    )
    test = datasets.MNIST(
        root=data_path, train=False, download=True, transform=transform
    )

    train_idx = [
        i for i, y in enumerate(full_train.targets.tolist()) if y in label_filter
    ]
    test_idx = [i for i, y in enumerate(test.targets.tolist()) if y in label_filter]
    filtered_train = Subset(full_train, train_idx)
    filtered_test = Subset(test, test_idx)

    train_size = int(0.9 * len(filtered_train))
    val_size = len(filtered_train) - train_size
    generator = torch.Generator().manual_seed(seed)
    train_split, val_split = random_split(
        filtered_train, [train_size, val_size], generator=generator
    )

    pos = params.experiment.pos
    train_ds = ArtifactDataset(train_split, pos, apply_artifact=artifact)
    val_ds = ArtifactDataset(val_split, pos, apply_artifact=artifact)
    test_ds = ArtifactDataset(filtered_test, pos, apply_artifact=artifact)

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=train_loader_shuffle),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
    )


# ---------------------------------------------------------------------------
# ImageNet (ResNet experiment)
# ---------------------------------------------------------------------------

IMG_EXTENSIONS = (".jpeg", ".jpg", ".png")
HF_DATASET = "ILSVRC/imagenet-1k"
HF_REVISION = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"


def imagenet_class_dir(wnid: str, folder: str) -> Path:
    """Local directory holding the clean images of one ImageNet class.

    ``folder`` is the on-disk split name (``"train"`` / ``"val"``), which maps
    the HF split ``"train"`` -> ``imagenet_train`` and ``"validation"`` ->
    ``imagenet_val``.
    """
    return (
        get_git_root()
        / "data"
        / "images"
        / "ImageNet"
        / f"imagenet_{folder}"
        / "nologo"
        / wnid
    )


def list_class_image_paths(directory: Path) -> list[Path]:
    """Sorted image paths under ``directory`` (deterministic order)."""
    return sorted(p for p in directory.rglob("*") if p.suffix.lower() in IMG_EXTENSIONS)


def load_imagenet_class_images(
    label: int = GARBAGE_TRUCK_IDX,
    wnid: str = GARBAGE_TRUCK_WNID,
    split: HubSplit = "train",
    num_images: int | None = 1300,
    download: bool = True,
) -> list[Path]:
    """Local image paths for one ImageNet-1k class, fetching them if missing.

    Defaults to the **garbage-truck train** split -- the class the ResNet
    watermark concept is learned on. Images live under
    ``<repo>/data/images/ImageNet/imagenet_<folder>/nologo/<wnid>/``; if that directory has no
    images and ``download`` is set, they are streamed from the Hugging Face Hub
    (see :func:`_download_imagenet_class`).

    Args:
        label: imagenet-1k integer class label to keep.
        wnid: WordNet id, used to name the output folder.
        split: HF split, ``"train"`` or ``"validation"``.
        num_images: cap on images to fetch/return (``None`` -> all available).
        download: fetch from the Hub when no local images are found.

    Returns:
        Sorted list of local image paths (capped at ``num_images``).
    """
    folder = "train" if split == "train" else "val"
    out_dir = imagenet_class_dir(wnid, folder)
    paths = list_class_image_paths(out_dir)

    if not paths and download:
        paths = _download_imagenet_class(label, wnid, split, num_images, out_dir)
    if not paths:
        raise FileNotFoundError(
            f"No images under {out_dir}. Fetch them first "
            f"(download=True) or place the class's images there manually."
        )
    return paths if num_images is None else paths[:num_images]


def _download_imagenet_class(
    label: int,
    wnid: str,
    split: HubSplit,
    num_images: int | None,
    out_dir: Path,
) -> list[Path]:
    """Stream one imagenet-1k class from the Hub and copy it to ``out_dir``.

    imagenet-1k is gated: accept its terms on Hugging Face and authenticate
    (``hf auth login`` with a Read token, or set ``$HF_TOKEN``) once. The train
    shards are not class-sorted, so collecting one class scans a large fraction
    of the split -- expect train fetches to take a while; validation is quick.
    """
    try:
        dataset = load_dataset(
            HF_DATASET, split=split, streaming=True, revision=HF_REVISION
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not open '{HF_DATASET}'. It is gated: accept its terms on "
            "Hugging Face and authenticate (`hf auth login` or $HF_TOKEN)."
        ) from exc

    # decode=False keeps the original encoded JPEG bytes -- no re-encoding.
    dataset = dataset.cast_column("image", Image(decode=False))
    out_dir.mkdir(parents=True, exist_ok=True)

    copied: list[Path] = []
    total = "all" if num_images is None else str(num_images)
    logger.info(f"Streaming {HF_DATASET} [{split}] for label {label} ({wnid})...")
    for example in dataset:
        if example["label"] != label:
            continue
        raw = example["image"]
        name = Path(raw["path"]).name if raw.get("path") else ""
        if not name:
            name = f"{wnid}_{split}_{len(copied):04d}.JPEG"
        dst = out_dir / name
        dst.write_bytes(raw["bytes"])
        copied.append(dst)
        if num_images is not None and len(copied) >= num_images:
            break
    logger.info(f"Copied {len(copied)}/{total} images -> {out_dir}")
    return sorted(copied)


# ---- Convenience listers for the two experiment classes -------------------


def garbage_truck_train_paths(num_images: int | None = 1300) -> list[Path]:
    """Clean garbage-truck TRAIN image paths (the watermark concept class)."""
    return load_imagenet_class_images(
        GARBAGE_TRUCK_IDX, GARBAGE_TRUCK_WNID, "train", num_images
    )


def tow_truck_train_paths(num_images: int | None = 1300) -> list[Path]:
    """Clean tow-truck TRAIN image paths (used only to fit A)."""
    return load_imagenet_class_images(
        TOW_TRUCK_IDX, TOW_TRUCK_WNID, "train", num_images
    )


def tow_truck_val_paths(num_images: int | None = None) -> list[Path]:
    """Clean tow-truck VALIDATION image paths (the model-steering set)."""
    return load_imagenet_class_images(
        TOW_TRUCK_IDX, TOW_TRUCK_WNID, "validation", num_images
    )


# ---- Multi-class A-fit set, staged on cluster scratch ----------------------

# Root of the staged multi-class A-fit images. The default points at the
# cluster-wide scratch dir /temp (which already exists; only spec-keyed
# subfolders are created inside it), keeping the sample out of the repo's
# data/ folder. Override with $AFIT_STAGE_DIR.
AFIT_STAGE_DIR_ENV = "AFIT_STAGE_DIR"
AFIT_STAGE_ROOT = Path("/temp")


def a_fit_multiclass_stage_dir(num_images: int, max_per_class: int, seed: int) -> Path:
    """Spec-keyed staging folder: same spec -> same folder -> images reused."""
    root = os.environ.get(AFIT_STAGE_DIR_ENV)
    base = (
        Path(root)
        if root
        else AFIT_STAGE_ROOT / getpass.getuser() / "imagenet_afit_multiclass"
    )
    return base / f"n{num_images}_pc{max_per_class}_seed{seed}"


def stage_a_fit_multiclass_images(
    num_images: int = A_FIT_MAX_IMAGES,
    max_per_class: int = 4,
    seed: int = 0,
    stage_dir: Path | None = None,
) -> list[Path]:
    """Stage a fixed-size ImageNet-1k TRAIN sample spread across many classes.

    Streams the (shard-shuffled, seeded) train split and keeps at most
    ``max_per_class`` images per class until ``num_images`` are collected, so
    the sample spans at least ``num_images / max_per_class`` distinct classes.
    Files are written once into a spec-keyed folder on cluster scratch and a
    ``manifest.txt`` (stream order) is written last; a later call with the same
    spec reuses the staged images instead of re-downloading. ``/temp`` is
    node-local, per-head SSD scratch that the cluster purges after 7 days, so
    every reuse touches the files to extend their lifetime, and a partially
    expired folder is simply re-staged (deterministic: same spec -> same
    files). Nothing is deleted here, and the repo's ``data/`` folder is not
    touched.

    imagenet-1k is gated: accept its terms on Hugging Face and authenticate
    (``hf auth login`` with a Read token, or set ``$HF_TOKEN``) once.
    """
    stage_dir = stage_dir or a_fit_multiclass_stage_dir(num_images, max_per_class, seed)
    manifest = stage_dir / "manifest.txt"
    if manifest.exists():
        paths = [stage_dir / name for name in manifest.read_text().splitlines() if name]
        if len(paths) == num_images and all(p.exists() for p in paths):
            # Touch everything so the cluster's 7-day /temp cleanup does not
            # expire a set that is still in active use.
            for p in (*paths, manifest):
                os.utime(p)
            logger.info(
                f"  A-fit multiclass: reusing {len(paths)} staged images in {stage_dir}"
            )
            return paths
        logger.info(
            f"  A-fit multiclass: {stage_dir} is incomplete "
            f"({sum(p.exists() for p in paths)}/{num_images} images present; "
            f"likely the 7-day /temp cleanup) -- re-staging."
        )

    try:
        dataset = load_dataset(
            HF_DATASET, split="train", streaming=True, revision=HF_REVISION
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not open '{HF_DATASET}'. It is gated: accept its terms on "
            "Hugging Face and authenticate (`hf auth login` or $HF_TOKEN)."
        ) from exc

    # decode=False BEFORE shuffle: the shuffle buffer then holds encoded JPEG
    # bytes (~100KB each) instead of decoded images, keeping the seeded
    # shard-shuffle + 10k buffer around 1GB of RAM.
    dataset = dataset.cast_column("image", Image(decode=False))
    dataset = dataset.shuffle(seed=seed, buffer_size=10_000)
    stage_dir.mkdir(parents=True, exist_ok=True)

    per_class: Counter[int] = Counter()
    staged: list[Path] = []
    logger.info(
        f"Streaming {HF_DATASET} [train] for {num_images} images "
        f"(<= {max_per_class}/class, seed {seed}) -> {stage_dir}"
    )
    for example in dataset:
        label = int(example["label"])
        if per_class[label] >= max_per_class:
            continue
        dst = stage_dir / f"{label:04d}_{per_class[label]:02d}.JPEG"
        dst.write_bytes(example["image"]["bytes"])
        per_class[label] += 1
        staged.append(dst)
        if len(staged) >= num_images:
            break
    if len(staged) < num_images:
        raise RuntimeError(f"Stream exhausted after {len(staged)}/{num_images} images.")
    # Atomic manifest write: concurrent tasks staging the same node-local
    # folder (same seed -> same bytes) must never see a half-written manifest.
    tmp = manifest.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text("\n".join(p.name for p in staged) + "\n")
    os.replace(tmp, manifest)
    logger.info(
        f"  A-fit multiclass: staged {len(staged)} images across "
        f"{len(per_class)} classes -> {stage_dir}"
    )
    return staged


def a_fit_multiclass_paths(spec: AFitSpec) -> list[Path]:
    """A-fit image paths for a params ``a_fit`` block of mode "multiclass"."""
    return stage_a_fit_multiclass_images(
        num_images=spec.num_images,
        max_per_class=spec.max_per_class,
        seed=spec.seed,
    )


def a_fit_train_paths(max_images: int = A_FIT_MAX_IMAGES) -> list[Path]:
    """Concept-neutral A-fit images: garbage-truck + tow-truck TRAIN images.

    A is fit on the union of the two experiment classes. When more than
    ``max_images`` are present, a fixed seed-0 subsample keeps the activation
    extraction bounded and reproducible.
    """
    paths = garbage_truck_train_paths() + tow_truck_train_paths()
    if len(paths) > max_images:
        rng = np.random.default_rng(0)
        keep = sorted(rng.permutation(len(paths))[:max_images])
        logger.info(
            f"  A-fit images: using {max_images} of {len(paths)} (seed-0 subsample)"
        )
        paths = [paths[i] for i in keep]
    return paths
