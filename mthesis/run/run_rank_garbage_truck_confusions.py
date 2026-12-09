"""Rank ImageNet classes by how often they get mistaken for a target class.

For the ImageNet validation set, runs the pretrained source
(``resnet18.a1_in1k``) and target (``resnet18.tv_in1k``) ResNets over every
image of every class and counts how often each predicts TARGET_IDX (default:
garbage truck, 569). Classes are ranked by that count, descending, and
written to two CSVs (one per model) under OUTPUT_DIR -- the classes a model
most often confuses for the target sit at the top.

run with: sbatch apptainer/resnet/run_rank_garbage_truck_confusions.slurm
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger
from PIL import Image
from pydantic import NonNegativeInt, PositiveInt
from timm.data import ImageNetInfo  # type: ignore
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets.folder import default_loader

from mthesis.models.vision_models.resnet import (
    GARBAGE_TRUCK_IDX,
    SOURCE_MODEL,
    TARGET_MODEL,
    Transform,
    load_resnet,
)
from mthesis.preprocess.load_images import list_class_image_paths
from mthesis.run.common.cli import CliParameters, run_cli
from mthesis.utils.paths import get_git_root
from mthesis.utils.progress import track
from mthesis.utils.tables import table_text

NUM_CLASSES = 1000
TARGET_IDX = GARBAGE_TRUCK_IDX
DATA_ROOT = Path("/home/space/datasets/imagenet_torchvision/data/val")
OUTPUT_DIR = get_git_root() / "ckpts" / "resnet" / "rank_confusions"


class RankConfusionsParameters(CliParameters):
    split_dir: Path = DATA_ROOT
    """ImageNet split directory holding one folder per class wnid."""
    max_per_class: PositiveInt | None = None
    batch_size: PositiveInt = 64
    num_workers: NonNegativeInt = 8
    out_dir: Path = OUTPUT_DIR


def wnid_to_idx() -> dict[str, int]:
    """WNID -> canonical ImageNet-1k class index (matches pretrained model logits)."""
    return {
        wnid: idx
        for idx, wnid in enumerate(ImageNetInfo(subset="imagenet-1k").label_names())
    }


class WnidFolderDataset(Dataset[tuple[Image.Image, int]]):
    """One row per image: PIL image (untransformed) + its true class index.

    Left untransformed here since the source/target models each need their
    own resize/crop transform -- decoding once and transforming per-model in
    the prediction loop avoids reading every image off disk twice.
    """

    def __init__(self, samples: list[tuple[Path, int]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Image.Image, int]:
        path, label = self.samples[idx]
        return default_loader(str(path)), label


def _collate(
    batch: list[tuple[Image.Image, int]],
) -> tuple[list[Image.Image], torch.Tensor]:
    images, labels = zip(*batch, strict=False)
    return list(images), torch.tensor(labels, dtype=torch.long)


def gather_samples(
    split_dir: Path, class_to_idx: dict[str, int], max_per_class: int | None
) -> list[tuple[Path, int]]:
    """Every (image_path, class_idx) under ``split_dir`` (one subdir per WNID)."""
    samples: list[tuple[Path, int]] = []
    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        idx = class_to_idx.get(class_dir.name)
        if idx is None:
            continue
        paths = list_class_image_paths(class_dir)
        if max_per_class is not None:
            paths = paths[:max_per_class]
        samples += [(p, idx) for p in paths]
    return samples


@torch.no_grad()
def count_target_predictions(
    loader: DataLoader,
    models: dict[str, tuple[torch.nn.Module, Transform]],
    target_idx: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """{model_name: per-true-class count of images predicted as ``target_idx``}.

    Each array has shape ``(NUM_CLASSES,)``, indexed by the image's TRUE
    class. Both models are evaluated per batch so every image is decoded off
    disk exactly once.
    """
    counts = {name: np.zeros(NUM_CLASSES, dtype=np.int64) for name in models}
    for images, labels in track(loader, "Counting target predictions"):
        labels_np = labels.numpy()
        for name, (model, transform) in models.items():
            batch = torch.stack([transform(img) for img in images]).to(device)
            preds = model(batch).argmax(dim=1).cpu().numpy()
            hit_labels = labels_np[preds == target_idx]
            if len(hit_labels):
                np.add.at(counts[name], hit_labels, 1)
    return counts


def build_rank_table(
    samples: list[tuple[Path, int]],
    counts: np.ndarray,
    idx_to_wnid: dict[int, str],
    info: ImageNetInfo,
) -> pd.DataFrame:
    """Per-class confusion count/fraction, sorted most- to least-confused."""
    labels = np.array([label for _, label in samples])
    n_per_class = np.bincount(labels, minlength=NUM_CLASSES)
    present = np.flatnonzero(n_per_class > 0)
    rows = [
        {
            "class_idx": int(c),
            "wnid": idx_to_wnid.get(int(c), ""),
            "class_name": info.index_to_description(int(c)).split(",")[0],
            "n_images": int(n_per_class[c]),
            "count_predicted_target": int(counts[c]),
            "fraction_predicted_target": float(counts[c] / n_per_class[c]),
        }
        for c in present
    ]
    return (
        pd.DataFrame(rows)
        .sort_values("count_predicted_target", ascending=False)
        .reset_index(drop=True)
    )


def main(args: RankConfusionsParameters) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class_to_idx = wnid_to_idx()
    idx_to_wnid = {idx: wnid for wnid, idx in class_to_idx.items()}
    info = ImageNetInfo(subset="imagenet-1k")
    target_name = info.index_to_description(TARGET_IDX).split(",")[0].replace(" ", "_")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    samples = gather_samples(args.split_dir, class_to_idx, args.max_per_class)
    if not samples:
        raise FileNotFoundError(f"No labelled images found under {args.split_dir}")
    logger.info(
        f"target: {target_name} (idx {TARGET_IDX})  split_dir: {args.split_dir}  "
        f"images: {len(samples)}  device: {device}"
    )

    dataset = WnidFolderDataset(samples)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=_collate,
    )

    models = {
        "source": load_resnet(SOURCE_MODEL, device),
        "target": load_resnet(TARGET_MODEL, device),
    }
    counts = count_target_predictions(loader, models, TARGET_IDX, device)

    for name in models:
        df = build_rank_table(samples, counts[name], idx_to_wnid, info)
        out_path = args.out_dir / f"{target_name}_confusions_{name}.csv"
        df.to_csv(out_path, index=False)
        logger.info(
            table_text(
                df.head(15), f"top 15 classes confused for {target_name} ({name} model)"
            )
        )
        logger.info(f"wrote {out_path}")


if __name__ == "__main__":
    run_cli(main, RankConfusionsParameters)
