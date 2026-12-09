"""Main experiment:
ResNet-18 A1 -> ResNet-18 TV, file: params/resnet/vision_model/resnet18.yaml

Architecture robustness:
ResNet-18 TV -> ResNet-18 A1, file: params/resnet/vision_model/resnet18_robustness.yaml
ResNet-34 A1 -> ResNet-34 TV, file: params/resnet/vision_model/resnet34_robustness.yaml
ResNet-50 A1 -> ResNet-50 TV, file: params/resnet/vision_model/resnet50_robustness.yaml
"""

import os
from typing import Literal, get_args

import timm
import torch
import torch.nn as nn
import yaml

from mthesis.utils.image_types import Transform
from mthesis.utils.paths import get_git_root

# Models
SOURCE_MODEL = "resnet18.a1_in1k"
TARGET_MODEL = "resnet18.tv_in1k"

VISION_MODEL_DIR = get_git_root() / "params" / "resnet" / "vision_model"


def load_vision_model_config(name: str) -> dict:
    """Read one ``params/resnet/vision_model/<name>.yaml`` source/target config."""
    path = VISION_MODEL_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"Unknown ResNet vision-model config {name!r}: {path} not found"
        )
    with path.open() as f:
        return yaml.safe_load(f)["models"]


# ImageNet-1k class indices (both models share the standard 1k label space).
GARBAGE_TRUCK_IDX = 569
TOW_TRUCK_IDX = 864
GARBAGE_TRUCK_WNID = "n03417042"
TOW_TRUCK_WNID = "n04461696"

# TRUCK WNID
TRUCK_CLASSES_WNID: dict[str, tuple[int, str]] = {
    "garbage_truck": (GARBAGE_TRUCK_IDX, GARBAGE_TRUCK_WNID),
    "tow_truck": (TOW_TRUCK_IDX, TOW_TRUCK_WNID),
    "fire_engine": (555, "n03345487"),
    "pickup": (717, "n03930630"),
    "moving_van": (675, "n03796401"),
}
TRUCK_SUBSET_IDX: list[int] = [idx for idx, _wnid in TRUCK_CLASSES_WNID.values()]

# Ordered ResNet-18 stages (timm attribute names). A cut "after layerX" keeps
# everything up to and including layerX in part 1, the rest in part 2.
RESNET18_STAGES = [
    "conv1",
    "bn1",
    "act1",
    "maxpool",
    "layer1",
    "layer2",
    "layer3",
    "layer4",
    "global_pool",
    "fc",
]

# Output channel count of each residual stage's feature map.
STAGE_CHANNELS = {"layer1": 64, "layer2": 128, "layer3": 256, "layer4": 512}
CUT_LAYER_BY_IDX = {2: "layer2", 3: "layer3", 4: "layer4"}
DEFAULT_WATERMARK = "watermark_garbagetruck.png"
DEFAULT_SCALE = 0.35
DEFAULT_OPACITY = 0.5
WatermarkPosition = Literal[
    "center", "top-left", "top-right", "bottom-left", "bottom-right"
]
DEFAULT_POSITION: WatermarkPosition = "center"
DEFAULT_MARGIN = 0.03


def run_stages(model: nn.Module, x: torch.Tensor, stages: list[str]) -> torch.Tensor:
    """Run `x` through the named ResNet stages, in order.

    Flattens before `fc` so the classifier head works whether or not timm's
    `global_pool` already flattened its output.
    """
    for name in stages:
        if name == "fc" and x.dim() > 2:
            x = torch.flatten(x, 1)
        x = getattr(model, name)(x)
    return x


def stages_upto(cut_layer: str) -> list[str]:
    """Stages from the input up to and including `cut_layer` (= part 1)."""
    i = RESNET18_STAGES.index(cut_layer)
    return RESNET18_STAGES[: i + 1]


def stages_after(cut_layer: str) -> list[str]:
    """Stages strictly after `cut_layer`, ending with global_pool + fc (= part 2)."""
    i = RESNET18_STAGES.index(cut_layer)
    return RESNET18_STAGES[i + 1 :]


# ---------------------------------------------------------------------------
# Model loading + pooling + garbage-truck rank (pure model ops, no image IO)
# ---------------------------------------------------------------------------


# Every model in a pair is run at this resolution, overriding the per-checkpoint
# ``input_size`` timm resolves. The a3_in1k weights carry a 160px train
# resolution (their 224px eval size lives in ``test_input_size``), while
# a1_in1k/tv_in1k carry 224px -- so without this pin an a3 -> a1 pair produces
# 10x10 token grids on one side and 14x14 on the other, and nothing that pairs
# source with target tokens (the A fit, the probe rows, the heatmaps) lines up.
# 224 is the eval resolution of all of them, so pinning it leaves the existing
# a1/tv pairs bit-identical.
RESNET_INPUT_SIZE = 224


ResnetPreprocessing = Literal["native", "tv"]
PREPROCESSING_ENV = "RESNET_PREPROCESSING"
TV_PREPROCESSING_MODEL = "resnet18.tv_in1k"


def resnet_preprocessing() -> ResnetPreprocessing:
    """Inference transform of every ResNet: each checkpoint's own, or tv's for all, from $RESNET_PREPROCESSING."""
    value = os.environ.get(PREPROCESSING_ENV, "native")
    if value == "native":
        return "native"
    if value == "tv":
        return "tv"
    raise ValueError(
        f"{PREPROCESSING_ENV} must be one of {get_args(ResnetPreprocessing)}, got {value!r}"
    )


def preprocessing_suffix() -> str:
    """Path suffix that keeps activations and ckpts of the two preprocessings apart."""
    return "" if resnet_preprocessing() == "native" else "_tvprep"


def load_resnet(
    name: str, device: torch.device, input_size: int = RESNET_INPUT_SIZE
) -> tuple[nn.Module, Transform]:
    """Load a pretrained timm ResNet (eval mode) with its inference transform.

    The transform is the checkpoint's own (or tv's, see
    :func:`resnet_preprocessing`), except for the input resolution, which is
    forced to ``input_size`` -- see :data:`RESNET_INPUT_SIZE`.
    """
    model = timm.create_model(name, pretrained=True)
    model = model.to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)  # type: ignore[attr-defined]
    cfg["input_size"] = (cfg["input_size"][0], input_size, input_size)
    if resnet_preprocessing() == "tv":
        # One resize and crop for source and target, so equal token positions
        # cover the same pixels.
        tv = timm.models.get_pretrained_cfg(TV_PREPROCESSING_MODEL)
        if tv is None:
            raise ValueError(f"timm has no pretrained config {TV_PREPROCESSING_MODEL}")
        cfg |= {
            "interpolation": tv.interpolation,
            "mean": tv.mean,
            "std": tv.std,
            "crop_pct": tv.crop_pct,
            "crop_mode": tv.crop_mode,
        }
    transform = timm.data.create_transform(**cfg, is_training=False)  # type: ignore[attr-defined]
    return model, transform


def transform_input_size(transform: Transform) -> int:
    """The square input resolution a timm inference ``transform`` crops to."""
    for t in reversed(getattr(transform, "transforms", [])):
        size = getattr(t, "size", None)
        if size is None:
            continue
        return int(size[0]) if isinstance(size, (tuple, list)) else int(size)
    raise ValueError(f"No sized step in transform: {transform}")


def gtruck_rank_from_logits(
    logits: torch.Tensor, target_idx: int = GARBAGE_TRUCK_IDX
) -> torch.Tensor:
    """1-based rank of the ``target_idx`` class in each row of ``logits``."""
    target = logits[:, target_idx : target_idx + 1]
    return (logits > target).sum(dim=1) + 1


def subset_rank_from_logits(
    logits: torch.Tensor,
    subset_idx: list[int] = TRUCK_SUBSET_IDX,
    target_idx: int = GARBAGE_TRUCK_IDX,
) -> torch.Tensor:
    """1-based rank of ``target_idx`` among ``subset_idx`` only (1 .. len(subset)).

    ``subset_idx`` must contain ``target_idx``. Rank 1 means garbage truck
    beats every other class in the subset, i.e. it is the restricted-argmax
    prediction; the 1000-class rank of ``gtruck_rank_from_logits`` can be far
    worse at the same time.
    """
    target = logits[:, target_idx : target_idx + 1]
    return (logits[:, subset_idx] > target).sum(dim=1) + 1
