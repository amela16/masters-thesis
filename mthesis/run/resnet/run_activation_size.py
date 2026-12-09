"""Runs 9 ResNet models over layer 3/4

Resnet Models: ResNet-18, ResNet-34, ResNet50, three training recipes: a1, a3, tv
resnet18.a1_in1k
resnet18.a3_in1k
resnet18.tv_in1k
resnet34.a1_in1k
...
resnet50.tv_in1k

Cut Layer Idx: 3/4

Images: Val Images Truck Classes ImageNet
Measure magnitude of intermediate activations in several ResNet models
Activations live at different scales, to compare the steering (alpha * v, where v is unit length)
across different models we measure the scale as follow:

For every model and layer, the scale is taken over the per-position channel
vectors ``f = feat[i, :, h, w]`` (the vectors the steering shifts):

    rms_norm              sqrt(E ||f||^2)
                          alpha / rms_norm = relative perturbation

Images: by default the validation images of the five truck-confusion classes,
i.e. exactly the images the steering sweeps run on. ``image_set=val`` uses
``images_per_class`` images of every ImageNet val class instead.

Every model runs at the pinned 224px resolution with its own inference
transform (``load_resnet``), as in the steering runs.

Run from the repo root::

    python -m mthesis.run.resnet.run_activation_size
    python -m mthesis.run.resnet.run_activation_size image_set=val images_per_class=5
"""

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from loguru import logger
from pydantic import NonNegativeInt, PositiveInt
from torch.utils.data import DataLoader

from mthesis.models.vision_models.resnet import (
    CUT_LAYER_BY_IDX,
    TRUCK_CLASSES_WNID,
    load_resnet,
    run_stages,
    stages_upto,
)
from mthesis.preprocess.compute_activations import ImageList
from mthesis.preprocess.load_images import list_class_image_paths
from mthesis.run.common.cli import CliParameters, run_cli
from mthesis.run.common.parameters import CutLayer
from mthesis.utils.paths import get_git_root
from mthesis.utils.progress import track
from mthesis.utils.save import save_table

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGENET_VAL_DATA = Path("/home/space/datasets/imagenet_torchvision/data/val")

DEFAULT_MODELS = [
    f"resnet{depth}.{recipe}_in1k"
    for depth in (18, 34, 50)
    for recipe in ("a1", "a3", "tv")
]
DEFAULT_LAYERS: list[CutLayer] = [3, 4]
DEFAULT_OUTPUT = (
    get_git_root() / "ckpts" / "resnet" / "activation_size" / "activation_size.csv"
)


class ActivationSizeParameters(CliParameters):
    models: list[str] = DEFAULT_MODELS
    """timm model names (default: resnet{18,34,50}.{a1,a3,tv}_in1k)."""
    layers: list[CutLayer] = DEFAULT_LAYERS
    """Cut-layer indices to measure."""
    image_set: Literal["truck", "val"] = "truck"
    """truck: val images of the five truck-confusion classes (the steering images); val: images_per_class
    images of every val class."""
    images_per_class: PositiveInt | None = None
    """Cap on images per class (default: all; set it for image_set=val)."""
    image_root: Path = IMAGENET_VAL_DATA
    """ImageNet val directory holding one folder per class wnid."""
    batch_size: PositiveInt = 100
    num_workers: NonNegativeInt = 8
    output: Path = DEFAULT_OUTPUT
    """CSV the rows are written to."""


def image_paths(
    image_root: Path, image_set: str, images_per_class: int | None
) -> list[Path]:
    """Sorted image paths of the requested set (deterministic across models)."""
    if image_set == "truck":
        class_dirs = [image_root / wnid for _idx, wnid in TRUCK_CLASSES_WNID.values()]
    else:
        class_dirs = sorted(d for d in image_root.iterdir() if d.is_dir())
    paths = []
    for class_dir in class_dirs:
        class_paths = list_class_image_paths(class_dir)
        if not class_paths:
            raise SystemExit(f"no images under {class_dir}")
        paths.extend(class_paths[:images_per_class])
    return paths


class LayerStats:
    """Running RMS norm of the per-position channel vectors of one layer."""

    def __init__(self) -> None:
        self.shape: tuple[int, int, int] | None = None
        self.n_positions = 0
        self.sq_sum = 0.0  # sum ||f||^2 over positions

    def update(self, feat: torch.Tensor) -> None:
        feat = feat.double()
        b, c, h, w = feat.shape
        if self.shape is None:
            self.shape = (c, h, w)
        elif self.shape != (c, h, w):
            raise ValueError(f"feature shape changed: {self.shape} -> {(c, h, w)}")
        self.n_positions += b * h * w
        self.sq_sum += (feat**2).sum().item()  # sum of squared L2 norms

    def row(self) -> dict:
        return {"rms_norm": np.sqrt(self.sq_sum / self.n_positions)}


@torch.no_grad()
def model_rows(
    model_name: str,
    paths: list[Path],
    layers: list[CutLayer],
    args: ActivationSizeParameters,
) -> list[dict]:
    # Load ResNet
    model, transform = load_resnet(model_name, DEVICE)
    loader = DataLoader(
        ImageList(paths, transform),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=DEVICE.type == "cuda",
    )
    layer_names = [CUT_LAYER_BY_IDX[i] for i in sorted(layers)]
    stats = {name: LayerStats() for name in layer_names}
    for images in track(loader, model_name):
        x, done = images.to(DEVICE, non_blocking=True), []
        # forward pass till requested layer
        for name in layer_names:
            x = run_stages(model, x, [s for s in stages_upto(name) if s not in done])
            done = stages_upto(name)
            stats[name].update(x)

    depth, _, recipe = model_name.partition(".")
    rows = []
    for idx in sorted(layers):
        name = CUT_LAYER_BY_IDX[idx]
        row = {
            "model_name": model_name,
            "architecture": depth,
            "recipe": recipe.removesuffix("_in1k"),
            "layer": name,
            "cut_layer": idx,
            "image_set": args.image_set,
            **stats[name].row(),
        }
        logger.info(f"[{model_name}] {name}: rms_norm={row['rms_norm']:.3f}")
        rows.append(row)
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def main(args: ActivationSizeParameters) -> None:
    if not args.image_root.is_dir():
        raise SystemExit(f"ImageNet val set not found: {args.image_root}")

    paths = image_paths(args.image_root, args.image_set, args.images_per_class)
    logger.info(
        f"device: {DEVICE}; {len(paths)} images ({args.image_set}); "
        f"{len(args.models)} models x layers {args.layers}"
    )

    rows = []
    for model_name in args.models:
        rows.extend(model_rows(model_name, paths, args.layers, args))
        # Rewritten after every model, so a job that dies late keeps the rest.
        save_table(pd.DataFrame(rows), args.output, msg="activation size")


if __name__ == "__main__":
    run_cli(main, ActivationSizeParameters)
