r"""How the watermark shifts the target ResNet's predictions among the truck classes.

Every image of every requested class is classified by the argmax over the logits
of those classes only, clean and with the watermark stamped at scale s. For every
class j:

    delta p_j(s) = p_j^wm(s) - p_j^clean

with p_j the fraction of all images predicted as j, so a class gains when images
of other classes flip into it. This is the quantity of
mthesis/vis/confusion/plot_delta_prediction_frequency.py, for the target model of
one vision-model pair.

Run from the repo root::

    python -m mthesis.run.resnet.run_watermark_sensitivity_resnet vision_model=resnet18

Writes ckpts/resnet/<subtree>/delta_prediction_frequency_scale_sweep.csv (one row
per image and scale) and .png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from loguru import logger
from matplotlib.axes import Axes
from PIL import Image
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn
from torchvision.datasets.folder import default_loader

from mthesis.models.vision_models.resnet import (
    TRUCK_CLASSES_WNID,
    Transform,
    load_resnet,
)
from mthesis.preprocess.apply_watermark import apply_watermark, load_watermark
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.parameters import ResnetStageParameters, UnitFloat
from mthesis.run.common.stage import Stage
from mthesis.run.resnet.run_explainmethods_resnet import WATERMARK_ARGS, WATERMARK_PATH
from mthesis.run.resnet.run_negative_steering import IMAGENET_VAL_DATA
from mthesis.run.resnet.run_steered_heatmaps_resnet import TruckClass, val_images
from mthesis.utils.progress import track
from mthesis.utils.save import save_table
from mthesis.vis.confusion.plot_delta_prediction_frequency import format_model_name

# Colors are fixed by the thesis figures; the markers keep orange and green
# apart for protan readers.
CLASS_STYLE: dict[TruckClass, tuple[str, str]] = {
    "garbage_truck": ("tab:red", "o"),
    "tow_truck": ("tab:blue", "s"),
    "fire_engine": ("tab:orange", "^"),
    "pickup": ("tab:green", "D"),
    "moving_van": ("tab:purple", "v"),
}
TRUCK_CLASSES: list[TruckClass] = list(CLASS_STYLE)
DEFAULT_SCALES = [round(0.1 * i, 1) for i in range(1, 13)]
STEM = "delta_prediction_frequency_scale_sweep"
CSV_COLS = [
    "model_name",
    "image_class",
    "image",
    "scale",
    "pred_clean",
    "pred_wm",
]


class WatermarkSensitivityResnetParameters(ResnetStageParameters):
    clean_neg_frac: UnitFloat = 1.0
    scales: list[PositiveFloat] = Field(default=DEFAULT_SCALES, min_length=1)
    """Watermark scales (fraction of the image width) to stamp."""
    image_classes: list[TruckClass] = Field(default=TRUCK_CLASSES, min_length=1)
    """ImageNet val classes; also the classes the argmax runs over."""
    max_images: PositiveInt = 50
    """Val images per class (ImageNet has 50)."""
    image_root: Path = IMAGENET_VAL_DATA
    """ImageNet val directory holding one folder per class wnid."""
    batch_size: PositiveInt = 25
    """Images per forward batch."""

    def out_dir(self) -> Path:
        return self.ckpts_dir(normalized=False)


def class_label(image_class: str) -> str:
    return image_class.replace("_", " ")


@torch.no_grad()
def subset_predictions(
    model: nn.Module,
    transform: Transform,
    images: list[Image.Image],
    classes: list[TruckClass],
    device: torch.device,
) -> list[TruckClass]:
    """Class of the highest logit among ``classes``, per image."""
    x = torch.stack([transform(im) for im in images]).to(device)
    subset = torch.tensor([TRUCK_CLASSES_WNID[c][0] for c in classes], device=device)
    winners = model(x)[:, subset].argmax(dim=1).cpu().tolist()
    return [classes[i] for i in winners]


def prediction_rows(
    model: nn.Module,
    transform: Transform,
    images: list[tuple[TruckClass, Path]],
    classes: list[TruckClass],
    scales: list[float],
    watermark: Image.Image,
    batch_size: int,
    device: torch.device,
) -> pd.DataFrame:
    """One row per (image, scale): predicted class clean and watermarked."""
    records: list[dict] = []
    for start in track(range(0, len(images), batch_size), "watermark scales"):
        chunk = images[start : start + batch_size]
        clean = [default_loader(str(path)) for _, path in chunk]
        pred_clean = subset_predictions(model, transform, clean, classes, device)
        for scale in scales:
            stamped = [
                apply_watermark(
                    im,
                    watermark,
                    scale=scale,
                    opacity=WATERMARK_ARGS.opacity,
                    position=WATERMARK_ARGS.position,
                    margin=WATERMARK_ARGS.margin,
                )
                for im in clean
            ]
            pred_wm = subset_predictions(model, transform, stamped, classes, device)
            records += [
                {
                    "image_class": image_class,
                    "image": path.name,
                    "scale": scale,
                    "pred_clean": pc,
                    "pred_wm": pw,
                }
                for (image_class, path), pc, pw in zip(
                    chunk, pred_clean, pred_wm, strict=True
                )
            ]
    return pd.DataFrame(records)


def delta_frequencies(df: pd.DataFrame, classes: list[TruckClass]) -> pd.DataFrame:
    """Per (scale, class j): share of all images predicted as j watermarked minus clean."""
    records = []
    for scale, part in df.groupby("scale", sort=False):
        clean = part["pred_clean"].value_counts(normalize=True)
        wm = part["pred_wm"].value_counts(normalize=True)
        records += [
            {
                "scale": scale,
                "image_class": c,
                "delta_freq": wm.get(c, 0.0) - clean.get(c, 0.0),
            }
            for c in classes
        ]
    return pd.DataFrame(records)


def plot_class_curves(ax: Axes, df: pd.DataFrame, x: str, y: str) -> None:
    """Mean of ``y`` per (image class, ``x``): one line per class with a +-1 SEM band."""
    stats = df.groupby(["image_class", x])[y].agg(["mean", "sem"]).reset_index()
    for image_class, (color, marker) in CLASS_STYLE.items():
        part = stats[stats["image_class"] == image_class]
        if part.empty:
            continue
        sem = part["sem"].fillna(0.0)
        ax.plot(
            part[x],
            part["mean"],
            color=color,
            marker=marker,
            lw=2,
            ms=6,
            label=class_label(image_class),
        )
        ax.fill_between(
            part[x],
            part["mean"] - sem,
            part["mean"] + sem,
            color=color,
            alpha=0.15,
            lw=0,
        )


def plot_delta_frequency(
    df: pd.DataFrame, classes: list[TruckClass], save_path: Path
) -> None:
    """Delta p_j of the target model against the watermark scale."""
    deltas = delta_frequencies(df, classes)
    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    plot_class_curves(ax, deltas, "scale", "delta_freq")
    ax.axhline(0.0, color="black", lw=1, alpha=0.4)
    ax.set_title(f"Target model ({format_model_name(df['model_name'].iloc[0])})")
    ax.set_xlabel("Watermark strength $s$")
    ax.set_ylabel(r"$\Delta p_j(s) = p_j^{wm}(s) - p_j^{clean}$")
    limit = 1.15 * max(deltas["delta_freq"].abs().max(), 1e-3)
    ax.set_ylim(-limit, limit)
    ax.grid(alpha=0.3)
    ax.legend(title="class $j$", fontsize=8)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main(params: WatermarkSensitivityResnetParameters) -> None:
    """Classify clean and watermarked val images with the target model."""
    images = val_images(params.image_root, params.image_classes, params.max_images)
    _, name = params.model_names()
    logger.info(f"target {name}: {len(images)} images x scales {params.scales}")
    model, transform = load_resnet(name, DEVICE)
    df = prediction_rows(
        model,
        transform,
        images,
        params.image_classes,
        params.scales,
        load_watermark(WATERMARK_PATH),
        params.batch_size,
        DEVICE,
    )
    df.insert(0, "model_name", name)
    df = df[CSV_COLS]
    out_dir = params.out_dir()
    save_table(df, out_dir / f"{STEM}.csv", "watermark prediction frequency")
    plot_delta_frequency(df, params.image_classes, out_dir / f"{STEM}.png")


class WatermarkSensitivityResnetStage(Stage[WatermarkSensitivityResnetParameters]):
    def output_dir(self) -> Path:
        return self.params.out_dir()

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(WatermarkSensitivityResnetStage)
