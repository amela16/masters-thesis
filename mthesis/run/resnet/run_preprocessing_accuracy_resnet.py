"""ImageNet validation accuracy of the a1 and tv ResNets under each other's preprocessing.

The a1 and tv checkpoints ship different inference transforms (a1: resize 235
bicubic, tv: resize 256 bilinear, both centre crop 224), so the same token
position covers different image content in source and target. Scoring every
model under both transforms shows what a shared preprocessing would cost.

run with: sbatch apptainer/resnet/run_preprocessing_accuracy_resnet.slurm
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import torch
from loguru import logger
from pydantic import NonNegativeInt, PositiveInt
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets.folder import default_loader

from mthesis.models.vision_models.resnet import Transform, load_resnet
from mthesis.run.common.cli import CliParameters, run_cli
from mthesis.run.run_rank_garbage_truck_confusions import (
    DATA_ROOT,
    gather_samples,
    wnid_to_idx,
)
from mthesis.utils.paths import get_git_root
from mthesis.utils.progress import track
from mthesis.utils.tables import table_text

ARCHS = ("resnet18", "resnet34", "resnet50")
RECIPES = ("a1_in1k", "tv_in1k")
OUTPUT_DIR = get_git_root() / "ckpts" / "resnet" / "preprocessing_accuracy"


class PreprocessingAccuracyParameters(CliParameters):
    split_dir: Path = DATA_ROOT
    """ImageNet split directory holding one folder per class wnid."""
    max_per_class: PositiveInt | None = None
    """Cap on images per class, for quick checks; None scores the full split."""
    batch_size: PositiveInt = 128
    num_workers: NonNegativeInt = 8
    out_dir: Path = OUTPUT_DIR


@dataclass(frozen=True)
class AccuracyRow:
    model: str
    arch: str
    recipe: str
    preprocessing: str
    native: bool
    n_images: int
    top1: float
    top5: float


class MultiTransformDataset(Dataset[tuple[dict[str, torch.Tensor], int]]):
    """Each image decoded once and transformed by every preprocessing, in the workers."""

    def __init__(
        self, samples: list[tuple[Path, int]], transforms: dict[str, Transform]
    ) -> None:
        self.samples = samples
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[dict[str, torch.Tensor], int]:
        path, label = self.samples[idx]
        img = default_loader(str(path))
        return {name: tf(img) for name, tf in self.transforms.items()}, label


def native_preprocessing(
    transform: Transform, preprocessings: dict[str, Transform]
) -> str:
    """Name of the preprocessing identical to ``transform``."""
    for name, candidate in preprocessings.items():
        if str(candidate) == str(transform):
            return name
    raise ValueError(f"Transform matches no known preprocessing:\n{transform}")


@torch.no_grad()
def count_hits(
    loader: DataLoader, models: dict[str, torch.nn.Module], device: torch.device
) -> dict[tuple[str, str], tuple[int, int]]:
    """Top-1 and top-5 hit counts per (model, preprocessing)."""
    top1: dict[tuple[str, str], int] = {}
    top5: dict[tuple[str, str], int] = {}
    for inputs, labels in track(loader, "Scoring ImageNet val"):
        labels = labels.to(device)
        for prep, batch in inputs.items():
            batch = batch.to(device, non_blocking=True)
            for name, model in models.items():
                hits = model(batch).topk(5, dim=1).indices == labels[:, None]
                key = (name, prep)
                top1[key] = top1.get(key, 0) + int(hits[:, 0].sum())
                top5[key] = top5.get(key, 0) + int(hits.any(dim=1).sum())
    return {key: (top1[key], top5[key]) for key in top1}


def main(args: PreprocessingAccuracyParameters) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = {
        f"{a}.{r}": load_resnet(f"{a}.{r}", device) for a in ARCHS for r in RECIPES
    }
    # Every arch of a recipe shares one transform; checked per model below.
    preprocessings = {r: loaded[f"{ARCHS[0]}.{r}"][1] for r in RECIPES}
    native = {
        name: native_preprocessing(tf, preprocessings)
        for name, (_, tf) in loaded.items()
    }
    for name, (_, tf) in loaded.items():
        logger.info(f"{name}: native preprocessing {native[name]}\n{tf}")

    samples = gather_samples(args.split_dir, wnid_to_idx(), args.max_per_class)
    if not samples:
        raise FileNotFoundError(f"No labelled images found under {args.split_dir}")
    logger.info(
        f"split_dir: {args.split_dir}  images: {len(samples)}  device: {device}"
    )

    loader = DataLoader(
        MultiTransformDataset(samples, preprocessings),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        # Python 3.14 defaults to forkserver, whose workers re-import this module,
        # and pydantic cannot read attribute docstrings from __mp_main__.
        multiprocessing_context="fork" if args.num_workers else None,
    )
    hits = count_hits(
        loader, {name: model for name, (model, _) in loaded.items()}, device
    )

    n = len(samples)
    rows = [
        AccuracyRow(
            model=name,
            arch=name.split(".")[0],
            recipe=name.split(".")[1],
            preprocessing=prep,
            native=prep == native[name],
            n_images=n,
            top1=h1 / n,
            top5=h5 / n,
        )
        for (name, prep), (h1, h5) in sorted(hits.items())
    ]
    df = pd.DataFrame([asdict(row) for row in rows])
    native_top1 = df[df.native].set_index("model")["top1"]
    df["delta_top1_vs_native"] = df.top1 - df.model.map(native_top1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "preprocessing_accuracy.csv"
    df.to_csv(out_path, index=False)
    logger.info(table_text(df, "ImageNet val accuracy per model and preprocessing"))
    logger.info(f"wrote {out_path}")


if __name__ == "__main__":
    run_cli(main, PreprocessingAccuracyParameters)
