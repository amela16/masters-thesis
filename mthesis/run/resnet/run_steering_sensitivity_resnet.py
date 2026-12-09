r"""Own-class rank of the target ResNet as the watermark concept is steered out or in.

On the ImageNet val images of class j, a unit target-space concept direction u
is added to the cut-layer tokens with strength s, and the rank of class j among
the target model's logits of the five truck classes (1 .. 5) is recorded:

    s < 0, watermarked images:  h_wm    + s * m * u
    s >= 0, clean images:       h_clean + s * m * u

m is 1 on the tokens the watermark covers (tokens=covered) or on every token
(tokens=all). s = 0 is scored on the watermarked images as well, as the
reference the negative strengths start from.

Run from the repo root::

    python -m mthesis.run.resnet.run_steering_sensitivity_resnet vision_model=resnet18
    python -m mthesis.run.resnet.run_steering_sensitivity_resnet tokens=all

Writes ckpts/resnet/<subtree>/model_steering_sensitivity[_alltokens].{csv,png}
(mean rank per class) and model_steering_sensitivity[_alltokens]_top1.png
(fraction of images whose own class ranks first).
"""

import re
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from loguru import logger
from PIL import Image
from pydantic import Field, PositiveInt
from torch import nn
from torchvision.datasets.folder import default_loader

from mthesis.models.vision_models.resnet import (
    CUT_LAYER_BY_IDX,
    TRUCK_CLASSES_WNID,
    Transform,
    load_resnet,
    run_stages,
    stages_after,
    stages_upto,
    subset_rank_from_logits,
)
from mthesis.preprocess.apply_watermark import (
    apply_watermark,
    load_watermark,
    transform_resize_crop,
    watermark_token_mask,
)
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.parameters import ResnetStageParameters, UnitFloat
from mthesis.run.common.stage import Stage
from mthesis.run.config import (
    check_files_exist,
    extra_map_files,
    load_extra_map_specs,
    model_files,
)
from mthesis.run.resnet.run_explainmethods_resnet import (
    DEFAULT_PARAMS,
    WATERMARK_ARGS,
    WATERMARK_PATH,
)
from mthesis.run.resnet.run_negative_steering import IMAGENET_VAL_DATA
from mthesis.run.resnet.run_steered_heatmaps_resnet import (
    TruckClass,
    Variant,
    val_images,
)
from mthesis.run.resnet.run_watermark_sensitivity_resnet import (
    TRUCK_CLASSES,
    plot_class_curves,
)
from mthesis.transfer.concept_vectors import build_concept_vectors
from mthesis.utils.progress import track
from mthesis.utils.save import save_table

Tokens = Literal["covered", "all"]
DIRECTIONS = ["vmean_T", "vmean_fwd_ortho", "vmean_fwd_ls", "vmean_fwd_random"]
DEFAULT_STRENGTHS = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
BUILTIN_MAPS = {"ortho", "ls"}
MAP_OF_KEY = re.compile(r"^(?:v|vmean)_(?:fwd|geo)_(.+)$")
CSV_COLS = ["image_class", "image", "direction", "strength", "variant", "rank"]


class SteeringSensitivityResnetParameters(ResnetStageParameters):
    clean_neg_frac: UnitFloat = 1.0
    directions: list[str] = Field(default=DIRECTIONS, min_length=1)
    """Target-space concept vectors, one panel each (e.g. vmean_T, vmean_fwd_<map>, v_T)."""
    strengths: list[float] = Field(default=DEFAULT_STRENGTHS, min_length=1)
    """Steering strengths: negative ones act on watermarked images, the others on clean images."""
    tokens: Tokens = "covered"
    """Cut-layer tokens steered: the ones the watermark covers, or all of them."""
    image_classes: list[TruckClass] = Field(default=TRUCK_CLASSES, min_length=1)
    """ImageNet val classes; each is scored on the rank of its own class."""
    max_images: PositiveInt = 50
    """Val images per class (ImageNet has 50)."""
    image_root: Path = IMAGENET_VAL_DATA
    """ImageNet val directory holding one folder per class wnid."""
    params: Path = DEFAULT_PARAMS
    """extra_maps config JSON the maps were fitted with (locates e.g. A_random)."""

    def out_dir(self) -> Path:
        return self.ckpts_dir(normalized=False)

    def stem(self) -> str:
        suffix = "" if self.tokens == "covered" else f"_{self.tokens}tokens"
        return f"model_steering_sensitivity{suffix}"


def variants(strength: float) -> list[Variant]:
    """Images a strength acts on; 0 is scored on both."""
    if strength < 0:
        return ["wm"]
    return ["clean", "wm"] if strength == 0 else ["clean"]


def target_directions(
    params: SteeringSensitivityResnetParameters,
) -> dict[str, np.ndarray]:
    """The requested concept vectors of the fitted pair, as flat arrays."""
    ckpts = params.ckpts_dir(normalized=False)
    files = model_files(ckpts)
    maps = {
        m.group(1) for d in params.directions if (m := MAP_OF_KEY.match(d))
    } - BUILTIN_MAPS
    fitted = extra_map_files(ckpts, load_extra_map_specs(params.params))
    unknown_maps = sorted(m for m in maps if f"A_{m}" not in fitted)
    if unknown_maps:
        raise SystemExit(f"directions: no extra map {unknown_maps} in {params.params}")
    extra = {m: fitted[f"A_{m}"] for m in maps}
    check_files_exist(
        {**files, **{f"A_{m}": p for m, p in extra.items()}},
        produced_by="run_train_cavs_affinemaps_resnet",
    )
    vectors = build_concept_vectors(
        src_clf_path=files["source_clf"],
        tgt_clf_path=files["target_clf"],
        A_ortho_path=files["A_ortho"],
        A_ls_path=files["A_ls"],
        device=DEVICE,
        src_vmean_path=files["source_vmean"],
        tgt_vmean_path=files["target_vmean"],
        extra_map_paths=extra,
    )
    unknown = sorted(set(params.directions) - set(vectors))
    if unknown:
        raise SystemExit(f"directions: unknown {unknown}; available: {sorted(vectors)}")
    return {d: np.asarray(vectors[d][0]).reshape(-1) for d in params.directions}


def unit(direction: np.ndarray) -> torch.Tensor:
    """The direction as a unit-length float tensor, as in the steering sweeps."""
    u = np.asarray(direction, dtype=np.float32).reshape(-1)
    return torch.from_numpy(u / (np.linalg.norm(u) + 1e-8))


def coverage_mask(
    img: Image.Image,
    watermark: Image.Image,
    transform: Transform,
    grid_hw: tuple[int, int],
) -> torch.Tensor:
    """(H, W) float mask of the cut-layer tokens the watermark overlaps, as the probe labels them."""
    resize_size, crop_size = transform_resize_crop(transform)
    mask = watermark_token_mask(
        *img.size,
        *watermark.size,
        *grid_hw,
        resize_size,
        crop_size,
        scale=WATERMARK_ARGS.scale,
        position=WATERMARK_ARGS.position,
        margin=WATERMARK_ARGS.margin,
    )
    return torch.from_numpy(mask.reshape(grid_hw).astype(np.float32))


def token_mask(
    img: Image.Image,
    watermark: Image.Image,
    transform: Transform,
    grid_hw: tuple[int, int],
    tokens: Tokens,
) -> torch.Tensor:
    """(H, W) float mask of the steered cut-layer tokens."""
    if tokens == "all":
        return torch.ones(grid_hw)
    return coverage_mask(img, watermark, transform, grid_hw)


@torch.no_grad()
def steering_rows(
    model: nn.Module,
    transform: Transform,
    directions: dict[str, np.ndarray],
    strengths: list[float],
    images: list[tuple[TruckClass, Path]],
    cut_layer: str,
    tokens: Tokens,
    watermark: Image.Image,
    device: torch.device,
) -> pd.DataFrame:
    """One row per (image, direction, strength, variant): 5-truck rank of the image's own class."""
    front, back = stages_upto(cut_layer), stages_after(cut_layer)
    plan = [(name, s, v) for name in directions for s in strengths for v in variants(s)]
    units = {name: unit(d) for name, d in directions.items()}
    u = torch.stack([units[n] for n, _, _ in plan]).to(device)[:, :, None, None]
    s = torch.tensor([s for _, s, _ in plan], device=device)[:, None, None, None]
    on_wm = torch.tensor([v == "wm" for _, _, v in plan], device=device)
    on_wm = on_wm[:, None, None, None]

    records: list[dict] = []
    for image_class, path in track(images, "steering"):
        clean = default_loader(str(path))
        stamped = apply_watermark(clean, watermark, **vars(WATERMARK_ARGS))
        x = torch.stack([transform(clean), transform(stamped)]).to(device)
        h_clean, h_wm = run_stages(model, x, front)
        grid_hw = (h_clean.shape[-2], h_clean.shape[-1])
        mask = token_mask(clean, watermark, transform, grid_hw, tokens).to(device)
        h = torch.where(on_wm, h_wm, h_clean) + s * mask * u
        logits = run_stages(model, h, back)
        ranks = subset_rank_from_logits(
            logits, target_idx=TRUCK_CLASSES_WNID[image_class][0]
        )
        records += [
            {
                "image_class": image_class,
                "image": path.name,
                "direction": name,
                "strength": strength,
                "variant": variant,
                "rank": rank,
            }
            for (name, strength, variant), rank in zip(
                plan, ranks.cpu().tolist(), strict=True
            )
        ]
    return pd.DataFrame(records, columns=CSV_COLS)


def plot_steering_sensitivity(
    df: pd.DataFrame,
    y: str,
    ylabel: str,
    ylim: tuple[float, float],
    title: str,
    save_path: Path,
) -> None:
    """One panel per direction: mean of ``y`` per class against the steering strength.

    The line runs over the requested strengths (watermarked below 0, clean from 0 on).
    """
    directions = list(dict.fromkeys(df["direction"]))
    fig, axes = plt.subplots(
        1,
        len(directions),
        figsize=(4 * len(directions), 4),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    curve = df[(df["strength"] != 0) | (df["variant"] == "clean")]
    for ax, direction in zip(axes[0], directions, strict=True):
        plot_class_curves(ax, curve[curve["direction"] == direction], "strength", y)
        ax.axvline(0.0, color="0.5", lw=0.8, ls=":")
        ax.set_ylim(*ylim)
        ax.set_title(direction)
        ax.set_xlabel("steering strength $s$")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel(ylabel)
    axes[0, -1].legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main(params: SteeringSensitivityResnetParameters) -> None:
    """Steer the target model along every direction and rank each image's own class."""
    directions = target_directions(params)
    src_name, tgt_name = params.model_names()
    model, transform = load_resnet(tgt_name, DEVICE)
    images = val_images(params.image_root, params.image_classes, params.max_images)
    cut_layer = CUT_LAYER_BY_IDX[params.cut_layer]
    logger.info(
        f"{tgt_name}: {len(images)} images, {params.tokens} tokens of {cut_layer}, "
        f"directions {list(directions)}, strengths {params.strengths}"
    )
    df = steering_rows(
        model,
        transform,
        directions,
        params.strengths,
        images,
        cut_layer,
        params.tokens,
        load_watermark(WATERMARK_PATH),
        DEVICE,
    )
    out_dir, stem = params.out_dir(), params.stem()
    save_table(df, out_dir / f"{stem}.csv", "steering sensitivity")
    title = (
        f"Target {tgt_name} (source {src_name}), {cut_layer}, {params.tokens} tokens: "
        "s < 0 on watermarked, s >= 0 on clean images"
    )
    plot_steering_sensitivity(
        df,
        "rank",
        "mean rank of class $j$ among the 5 trucks",
        (0.8, 5.2),
        title,
        out_dir / f"{stem}.png",
    )
    plot_steering_sensitivity(
        df.assign(top1=df["rank"].eq(1).astype(float)),
        "top1",
        "fraction of class-$j$ images ranked first",
        (-0.03, 1.03),
        title,
        out_dir / f"{stem}_top1.png",
    )


class SteeringSensitivityResnetStage(Stage[SteeringSensitivityResnetParameters]):
    def output_dir(self) -> Path:
        return self.params.out_dir()

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(SteeringSensitivityResnetStage)
