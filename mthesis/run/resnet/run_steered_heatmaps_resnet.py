r"""Heatmaps of class logits of the target ResNet, unsteered vs steered.

Every val image of the image classes is explained, clean and watermarked, once
with the plain target model and once per alpha and direction u with

    f_alpha(x) = part2(part1(x) + alpha * u / |u|)[explain_class]

u being a target-space concept vector (default vmean_T, vmean_fwd_ortho,
vmean_fwd_ls) added after the cut layer, as in the model-steering sweeps, or
the isotropic random control v_T_random of those sweeps.
Clean images are steered with +alpha (adding the watermark), watermarked ones
with -alpha (removing it), so each steered row is read against the unsteered
other variant. The steering offset gets LRP's epsilon rule, so like any bias
it keeps its own share of the relevance instead of pushing it onto the pixels.

Writes ckpts/resnet/<subtree>/steered_heatmaps_<method>/<explain_class>/:
heatmaps.npz and <direction>/<image_class>_<image>.png.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import torch
from loguru import logger
from PIL import Image
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn
from torchvision.datasets.folder import default_loader
from torchvision.models import ResNet50_Weights
from zennit.rules import Epsilon

from mthesis.explainable.gradient_shap import gradient_shap
from mthesis.explainable.lrp import lrp
from mthesis.explainable.mlp_zero_or_one_explanations import integrated_gradients
from mthesis.explainable.resnet_watermark_explanations import (
    heatmap_to_common_frame,
    image_to_common_frame,
)
from mthesis.models.vision_models.resnet import (
    CUT_LAYER_BY_IDX,
    GARBAGE_TRUCK_IDX,
    TRUCK_CLASSES_WNID,
    Transform,
    gtruck_rank_from_logits,
    load_resnet,
    run_stages,
    stages_after,
    stages_upto,
)
from mthesis.preprocess.apply_watermark import apply_watermark, load_watermark
from mthesis.preprocess.load_images import list_class_image_paths
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.parameters import ResnetStageParameters, UnitFloat
from mthesis.run.common.stage import Stage
from mthesis.run.config import check_files_exist, model_files
from mthesis.run.resnet.run_explainmethods_resnet import (
    IG_CHUNK,
    IG_STEPS,
    WATERMARK_ARGS,
    WATERMARK_PATH,
)
from mthesis.run.resnet.run_negative_steering import IMAGENET_VAL_DATA
from mthesis.run.resnet.run_shap_resnet import CHUNK as SHAP_CHUNK
from mthesis.run.resnet.run_shap_resnet import N_SAMPLES as SHAP_SAMPLES
from mthesis.transfer.concept_vectors import (
    build_concept_vectors,
    random_transfer,
)
from mthesis.utils.progress import track

Method = Literal["lrp", "ig", "shap"]
TruckClass = Literal[
    "garbage_truck", "tow_truck", "fire_engine", "pickup", "moving_van"
]

IMAGENET_CLASSES: list[str] = ResNet50_Weights.DEFAULT.meta["categories"]
DIRECTIONS = ["vmean_T", "vmean_fwd_ortho", "vmean_fwd_ls", "v_T_random"]
Variant = Literal["clean", "wm"]

IMAGE_CLASSES: list[TruckClass] = ["tow_truck", "fire_engine", "pickup", "moving_van"]
VARIANT_SIGN: dict[Variant, float] = {"clean": 1.0, "wm": -1.0}
VARIANT_LABEL: dict[Variant, str] = {"clean": "clean", "wm": "watermarked"}
CLIP_PERCENTILE = 99.5


class SteeredHeatmapsResnetParameters(ResnetStageParameters):
    clean_neg_frac: UnitFloat = 1.0
    method: Method = "lrp"
    """Attribution method."""
    directions: list[str] = Field(default=DIRECTIONS, min_length=1)
    """Target-space concept vectors to steer along, e.g. vmean_T, vmean_fwd_ortho, v_T, v_T_random (control)."""
    alphas: list[PositiveFloat] = Field(default=[0.25, 0.5, 0.75, 1.0], min_length=1)
    """Steering strengths along the unit-normalised direction: +alpha on clean, -alpha on watermarked images.
    The unsteered model is always explained too. ResNet-18 layer-3 tokens have norm ~3, so alpha >= 2
    already leaves the activation manifold."""
    explain_classes: list[TruckClass] = Field(
        default=["tow_truck", "garbage_truck", "fire_engine", "pickup", "moving_van"],
        min_length=1,
    )
    """ImageNet classes whose logits are explained, each into its own folder."""
    image_classes: list[TruckClass] = Field(default=IMAGE_CLASSES, min_length=1)
    """ImageNet val classes whose images are explained."""
    variants: list[Variant] = Field(default=["clean", "wm"], min_length=1)
    """Image variants: clean (steered to add the watermark) and wm (steered to remove it)."""
    max_images: PositiveInt = 10
    """Val images per image class."""
    image_root: Path = IMAGENET_VAL_DATA
    """ImageNet val directory holding one folder per class wnid."""

    def out_dir(self) -> Path:
        return self.ckpts_dir(normalized=False) / f"steered_heatmaps_{self.method}"


class SteeringShift(nn.Module):
    """Adds a fixed offset to the cut-layer activations."""

    offset: torch.Tensor

    def __init__(self, offset: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("offset", offset)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.offset


class SteeredClassLogit(nn.Module):
    """One class logit of a ResNet whose cut-layer activations are shifted by ``offset``."""

    def __init__(
        self, model: nn.Module, cut_layer: str, offset: torch.Tensor, class_idx: int
    ) -> None:
        super().__init__()
        self.model = model
        self.front, self.back = stages_upto(cut_layer), stages_after(cut_layer)
        device = next(model.parameters()).device
        self.shift = SteeringShift(offset.reshape(1, -1, 1, 1).to(device))
        self.class_idx = class_idx

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self.shift(run_stages(self.model, x, self.front))
        return run_stages(self.model, h, self.back)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits(x)[:, self.class_idx]


@dataclass(frozen=True)
class Explanation:
    heatmap: np.ndarray  # (COMMON_HW, COMMON_HW), original-image frame
    logit: float  # explained class
    top1: int
    gtruck_rank: int  # 1-based, among all classes
    gtruck_prob: float  # softmax over all classes
    gap: float  # conservation (LRP) or completeness (IG, SHAP) gap
    truck_ranks: dict[str, int]


SCALAR_FIELDS = ("logit", "top1", "gtruck_rank", "gtruck_prob")


@dataclass(frozen=True)
class SteeredRow:
    variant: Variant
    image: np.ndarray  # (COMMON_HW, COMMON_HW, 3)
    alphas: list[float]  # signed, unsteered 0 first
    explanations: list[Explanation]


def steering_offset(direction: np.ndarray, alpha: float) -> torch.Tensor:
    """``alpha`` times the unit-normalised direction, as in the steering sweeps."""
    u = np.asarray(direction, dtype=np.float32).reshape(-1)
    return torch.from_numpy(alpha * u / (np.linalg.norm(u) + 1e-8))


def _inputs(
    img: Image.Image, transform: Transform, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(input, black, white): black is the IG/SHAP baseline, black/white bound LRP's ZBox rule."""

    def tensor(im: Image.Image) -> torch.Tensor:
        return transform(im).unsqueeze(0).to(device)

    black = Image.new("RGB", img.size, 0)
    white = Image.new("RGB", img.size, (255, 255, 255))
    return tensor(img), tensor(black), tensor(white)


def explain(
    head: SteeredClassLogit,
    img: Image.Image,
    transform: Transform,
    method: Method,
    seed: int,
) -> Explanation:
    """Heatmap, explained logit and top-1 class of ``head`` on ``img``."""
    device = head.shift.offset.device
    x, black, white = _inputs(img, transform, device)
    if method == "lrp":
        rule = [((SteeringShift,), Epsilon())]
        attr, gap = lrp(head, x, black, white, layer_map=rule)
    elif method == "ig":
        attr, gap = integrated_gradients(head, x, black, steps=IG_STEPS, chunk=IG_CHUNK)
    else:
        attr, gap = gradient_shap(
            head, x, black, n_samples=SHAP_SAMPLES, chunk=SHAP_CHUNK, seed=seed
        )
    hm = heatmap_to_common_frame(attr.sum(dim=0), img.width, img.height, transform)
    with torch.no_grad():
        logits = head.logits(x)
    return Explanation(
        heatmap=hm.cpu().numpy(),
        logit=logits[0, head.class_idx].item(),
        top1=int(logits.argmax().item()),
        gtruck_rank=int(gtruck_rank_from_logits(logits).item()),
        gtruck_prob=logits.softmax(dim=1)[0, GARBAGE_TRUCK_IDX].item(),
        gap=gap,
        truck_ranks={
            c: int(gtruck_rank_from_logits(logits, i).item())
            for c, (i, _) in TRUCK_CLASSES_WNID.items()
        },
    )


def plot_steered_grid(
    rows: list[SteeredRow], explained: str, title: str, save_path: Path
) -> None:
    """One row per variant: input image, unsteered heatmap, one heatmap per alpha, all on one scale."""
    ncols = 1 + len(rows[0].explanations)
    fig, axes = plt.subplots(
        len(rows),
        ncols,
        figsize=(2.3 * ncols, 3.1 * len(rows)),
        layout="constrained",
        squeeze=False,
    )
    # Shared so a weaker explanation after steering stays visible; clipped
    # because a few LRP hot pixels would otherwise wash out every panel.
    stacked = np.abs([e.heatmap for row in rows for e in row.explanations])
    vmax = float(np.percentile(stacked, CLIP_PERCENTILE)) or 1.0
    for ax_row, row in zip(axes, rows, strict=True):
        ax_row[0].imshow(row.image)
        ax_row[0].set_title(VARIANT_LABEL[row.variant], fontsize=8)
        for ax, alpha, e in zip(ax_row[1:], row.alphas, row.explanations, strict=True):
            im = ax.imshow(e.heatmap, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            label = "unsteered" if alpha == 0 else f"steered, alpha={alpha:+g}"
            ax.set_title(
                f"{label}\ntop-1: {IMAGENET_CLASSES[e.top1]}\n"
                f"{explained} logit {e.logit:.2f}\n"
                f"{'\n'.join(f'{c} rank {r}' for c, r in e.truck_ranks.items())}",
                fontsize=8,
            )
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=9)
    fig.colorbar(im, ax=axes[:, 1:].ravel().tolist(), shrink=0.8)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def explain_images(
    model: nn.Module,
    transform: Transform,
    directions: dict[str, np.ndarray],
    alphas: list[float],
    images: list[tuple[TruckClass, Path]],
    variants: list[Variant],
    cut_layer: str,
    explain_class: TruckClass,
    method: Method,
    watermark: Image.Image,
    out_dir: Path,
) -> None:
    """Write one plot per (image, direction) and all heatmaps to heatmaps.npz, one row per (image, variant)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    class_idx = TRUCK_CLASSES_WNID[explain_class][0]
    width = next(iter(directions.values())).size
    signed = {v: [VARIANT_SIGN[v] * a for a in alphas] for v in variants}

    def head(offset: torch.Tensor) -> SteeredClassLogit:
        return SteeredClassLogit(model, cut_layer, offset, class_idx)

    unsteered = head(torch.zeros(width))
    steered = {
        (name, v): [head(steering_offset(u, a)) for a in signed[v]]
        for name, u in directions.items()
        for v in variants
    }
    rows: dict[str, list[SteeredRow]] = {name: [] for name in directions}
    meta: list[tuple[TruckClass, Path]] = []
    for seed, (image_class, path) in enumerate(track(images, f"{method} heatmaps")):
        clean = default_loader(str(path))
        inputs: dict[Variant, Image.Image] = {
            "clean": clean,
            "wm": apply_watermark(clean, watermark, **vars(WATERMARK_ARGS)),
        }
        grids: dict[str, list[SteeredRow]] = {name: [] for name in directions}
        for v in variants:
            img = inputs[v]
            frame = image_to_common_frame(img)
            meta.append((image_class, path))
            base = explain(unsteered, img, transform, method, seed)
            for name in directions:
                steered_exps = [
                    explain(h, img, transform, method, seed) for h in steered[name, v]
                ]
                row = SteeredRow(v, frame, [0.0, *signed[v]], [base, *steered_exps])
                grids[name].append(row)
        for name, grid in grids.items():
            rows[name] += grid
            plot_steered_grid(
                grid,
                explained=explain_class.replace("_", " "),
                title=f"{image_class}: {path.stem}, steered along {name}",
                save_path=out_dir / name / f"{image_class}_{path.stem}.png",
            )

    gaps = [e.gap for rs in rows.values() for r in rs for e in r.explanations]
    logger.info(f"[{explain_class}] max {method} gap {max(gaps):.4f}")
    arrays: dict[str, np.ndarray] = {}
    for name, rs in rows.items():
        arrays[f"heatmap_{name}"] = np.array(
            [[e.heatmap for e in r.explanations] for r in rs], dtype=np.float32
        )
        for field in SCALAR_FIELDS:
            arrays[f"{field}_{name}"] = np.array(
                [[getattr(e, field) for e in r.explanations] for r in rs]
            )
    first = next(iter(rows.values()))
    np.savez(
        out_dir / "heatmaps.npz",
        images=np.stack([r.image for r in first]),
        variants=np.array([r.variant for r in first]),
        alphas=np.array([r.alphas for r in first]),
        image_classes=np.array([c for c, _ in meta]),
        image_paths=np.array([str(p) for _, p in meta]),
        explain_class_idx=np.array(class_idx),
        **arrays,  # type: ignore[arg-type]
    )
    logger.info(f"[{explain_class}] saved {len(first)} rows to {out_dir}")


def val_images(
    root: Path, classes: list[TruckClass], max_images: int
) -> list[tuple[TruckClass, Path]]:
    """(class, path) of the first ``max_images`` val images of every class."""
    images: list[tuple[TruckClass, Path]] = []
    for name in classes:
        folder = root / TRUCK_CLASSES_WNID[name][1]
        paths = list_class_image_paths(folder)[:max_images]
        if not paths:
            raise FileNotFoundError(f"no {name} images under {folder}")
        images.extend((name, p) for p in paths)
    return images


def main(params: SteeredHeatmapsResnetParameters) -> None:
    """Explain the target model's class logit with and without steering."""
    files = model_files(params.ckpts_dir(normalized=False))
    check_files_exist(files, produced_by="run_train_cavs_affinemaps_resnet")
    vectors = build_concept_vectors(
        src_clf_path=files["source_clf"],
        tgt_clf_path=files["target_clf"],
        A_ortho_path=files["A_ortho"],
        A_ls_path=files["A_ls"],
        device=DEVICE,
        src_vmean_path=files["source_vmean"],
        tgt_vmean_path=files["target_vmean"],
    )
    # Same seed as the model-steering sweeps, so the control is the same direction.
    vectors["v_T_random"] = random_transfer(
        A_random_path=files["A_random"],
        src_vmean_path=files["source_vmean"],
        device=DEVICE,
    )
    unknown = sorted(set(params.directions) - set(vectors))
    if unknown:
        raise SystemExit(f"directions: unknown {unknown}; available: {sorted(vectors)}")

    _, tgt_name = params.model_names()
    model, transform = load_resnet(tgt_name, DEVICE)
    images = val_images(params.image_root, params.image_classes, params.max_images)
    directions = {
        name: np.asarray(vectors[name][0]).reshape(-1) for name in params.directions
    }
    watermark = load_watermark(WATERMARK_PATH)
    logger.info(
        f"{tgt_name}: {params.method} of {params.explain_classes} on {len(images)} "
        f"images {params.variants}, steering {params.directions} at {params.alphas}"
    )
    for explain_class in params.explain_classes:
        explain_images(
            model,
            transform,
            directions,
            params.alphas,
            images,
            params.variants,
            CUT_LAYER_BY_IDX[params.cut_layer],
            explain_class,
            params.method,
            watermark,
            params.out_dir() / explain_class,
        )


class SteeredHeatmapsResnetStage(Stage[SteeredHeatmapsResnetParameters]):
    def output_dir(self) -> Path:
        return self.params.out_dir()

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(SteeredHeatmapsResnetStage)
