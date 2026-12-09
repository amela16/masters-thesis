r"""How the garbage-truck watermark shifts ResNet predictions over all 1000 ImageNet classes.

Every ImageNet val image (all 1000 classes) is classified by the full 1000-way
argmax of the source and target model of one vision-model pair, clean and with
the watermark stamped at each scale s. For every class j:

    delta p_j(s) = p_j^wm(s) - p_j^clean

with p_j the fraction of all images predicted as j, and likewise for the mean
softmax probability of j. If the watermark carries the garbage-truck concept,
garbage truck is the class that gains the most.

Run from the repo root::

    python -m mthesis.run.resnet.run_watermark_all_classes vision_model=resnet18

Writes ckpts/resnet[_tvprep]/test/watermark_all_classes/<vision_model>/
class_shift.csv (one row per model, scale and class) and per_image_predictions.csv
(1000-way argmax per image, model and variant).

run: sbatch apptainer/resnet/watermark_all_classes.slurm
plot: python -m mthesis.vis.confusion.plot_watermark_all_classes
"""

import os
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from loguru import logger
from PIL import Image
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets.folder import default_loader

from mthesis.models.vision_models.resnet import (
    Transform,
    load_resnet,
    load_vision_model_config,
    preprocessing_suffix,
)
from mthesis.preprocess.apply_watermark import apply_watermark, load_watermark
from mthesis.preprocess.load_images import list_class_image_paths
from mthesis.run.common.cli import CliParameters, run_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.resnet.run_evaluate_watermark_class_confusion import (
    WATERMARK_MARGIN,
    WATERMARK_OPACITY,
    WATERMARK_PATH,
    WATERMARK_POSITION,
    get_imagenet_class_names,
)
from mthesis.run.resnet.run_negative_steering import IMAGENET_VAL_DATA
from mthesis.utils.paths import get_git_root
from mthesis.utils.progress import track
from mthesis.utils.save import save_table

MODEL_KEYS = ("source", "target")
WATERMARK_SCALES = [0.3, 0.6, 0.9, 1.2]
SWEEP_NAME = "watermark_all_classes"


def sweep_dir() -> Path:
    """Folder holding one subfolder per vision model, apart per preprocessing."""
    return (
        get_git_root()
        / "ckpts"
        / f"resnet{preprocessing_suffix()}"
        / "test"
        / SWEEP_NAME
    )


class WatermarkAllClassesParameters(CliParameters):
    vision_model: str = "resnet18"
    """Name of a params/resnet/vision_model/<name>.yaml file."""
    scales: list[PositiveFloat] = Field(default=WATERMARK_SCALES, min_length=1)
    """Watermark scales (fraction of the image width) to stamp."""
    max_images: PositiveInt = 50
    """Val images per class (ImageNet has 50)."""
    image_root: Path = IMAGENET_VAL_DATA
    """ImageNet val directory holding one folder per class wnid."""
    output_dir: Path | None = None
    """Directory to write to (default: sweep_dir()/<vision_model>)."""
    batch_size: PositiveInt = 32
    """Images per forward batch."""
    num_workers: NonNegativeInt = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    """Data-loader processes that decode and stamp the images."""


def variant_names(scales: list[float]) -> list[str]:
    return ["clean", *(f"wm_{s:.2f}" for s in scales)]


class StampedImages(Dataset[dict[str, torch.Tensor]]):
    """Per image and model: the clean then every watermarked variant, transformed."""

    def __init__(
        self,
        paths: list[Path],
        transforms: dict[str, Transform],
        watermark: Image.Image,
        scales: list[float],
    ) -> None:
        self.paths = paths
        self.transforms = transforms
        self.watermark = watermark
        self.scales = scales

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        clean = default_loader(str(self.paths[index]))
        variants = [clean] + [
            apply_watermark(
                clean,
                self.watermark,
                scale=scale,
                opacity=WATERMARK_OPACITY,
                position=WATERMARK_POSITION,
                margin=WATERMARK_MARGIN,
            )
            for scale in self.scales
        ]
        return {
            key: torch.stack([transform(v) for v in variants])
            for key, transform in self.transforms.items()
        }


def val_paths(root: Path, max_images: int) -> list[Path]:
    """The first ``max_images`` val images of every class folder under ``root``."""
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    return [path for f in folders for path in list_class_image_paths(f)[:max_images]]


@torch.inference_mode()
def predict(
    models: dict[str, torch.nn.Module], loader: DataLoader, n_variants: int
) -> tuple[dict[str, npt.NDArray[np.int64]], dict[str, npt.NDArray[np.float64]]]:
    """Per model: 1000-way argmax (images x variants) and summed softmax (variants x classes)."""
    preds: dict[str, list[torch.Tensor]] = {key: [] for key in models}
    prob_sums: dict[str, torch.Tensor] = {}
    for batch in track(loader, "watermark all classes"):
        for key, model in models.items():
            x = batch[key].to(DEVICE)
            logits = model(x.flatten(0, 1)).unflatten(0, (x.shape[0], n_variants))
            preds[key].append(logits.argmax(dim=2).cpu())
            summed = logits.double().softmax(dim=2).sum(dim=0).cpu()
            prob_sums[key] = prob_sums[key] + summed if key in prob_sums else summed
    return (
        {key: torch.cat(p).numpy() for key, p in preds.items()},
        {key: p.numpy() for key, p in prob_sums.items()},
    )


def class_shift(
    preds: npt.NDArray[np.int64],
    prob_sums: npt.NDArray[np.float64],
    scales: list[float],
    class_names: list[str],
) -> pd.DataFrame:
    """Per (scale, class): share of images predicted as it and its mean softmax, clean and watermarked."""
    n_images, n_variants = preds.shape
    n_classes = len(class_names)
    freq = (
        np.stack(
            [np.bincount(preds[:, v], minlength=n_classes) for v in range(n_variants)]
        )
        / n_images
    )
    prob = prob_sums / n_images
    return pd.concat(
        pd.DataFrame(
            {
                "scale": scale,
                "class_index": np.arange(n_classes),
                "class_name": class_names,
                "freq_clean": freq[0],
                "freq_wm": freq[v],
                "delta_freq": freq[v] - freq[0],
                "prob_clean": prob[0],
                "prob_wm": prob[v],
                "delta_prob": prob[v] - prob[0],
            }
        )
        for v, scale in enumerate(scales, start=1)
    )


def main(params: WatermarkAllClassesParameters) -> None:
    """Classify clean and watermarked val images of all classes with source and target."""
    cfg = load_vision_model_config(params.vision_model)
    names = {key: cfg[key]["model_name"] for key in MODEL_KEYS}
    out_dir = params.output_dir or sweep_dir() / params.vision_model
    paths = val_paths(params.image_root, params.max_images)
    logger.info(f"{params.vision_model} {names}: {len(paths)} images x {params.scales}")

    loaded = {key: load_resnet(name, DEVICE) for key, name in names.items()}
    dataset = StampedImages(
        paths,
        {key: transform for key, (_, transform) in loaded.items()},
        load_watermark(WATERMARK_PATH),
        params.scales,
    )
    loader = DataLoader(
        dataset,
        batch_size=params.batch_size,
        num_workers=params.num_workers,
        # Python 3.14's default forkserver re-imports this module in every
        # worker, where pydantic cannot read the parameter docstrings.
        multiprocessing_context="fork" if params.num_workers else None,
        pin_memory=DEVICE.type == "cuda",
    )
    variants = variant_names(params.scales)
    preds, prob_sums = predict(
        {key: model for key, (model, _) in loaded.items()}, loader, len(variants)
    )

    class_names = get_imagenet_class_names()
    shift = pd.concat(
        class_shift(preds[key], prob_sums[key], params.scales, class_names).assign(
            model=key, model_name=names[key]
        )
        for key in MODEL_KEYS
    )
    save_table(
        shift[["model", "model_name", *shift.columns[:-2]]],
        out_dir / "class_shift.csv",
        "per-class watermark shift",
    )
    per_image = pd.DataFrame(
        {
            "image": [f"{p.parent.name}/{p.name}" for p in paths],
            **{
                f"{key}_{variant}": preds[key][:, v]
                for key in MODEL_KEYS
                for v, variant in enumerate(variants)
            },
        }
    )
    save_table(per_image, out_dir / "per_image_predictions.csv", "per-image argmax")


if __name__ == "__main__":
    run_cli(main, WatermarkAllClassesParameters)
