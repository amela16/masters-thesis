from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from mthesis.models.affine_mappings.specs import AFitSpec, ExtraMapSpecs
from mthesis.utils.image_types import Transform

Split = Literal["train", "val", "test"]


@dataclass
class Experiment:
    """A binary concept: which MNIST classes count as positive vs negative.

    ``pos``/``neg`` are the probe digits (CAV probes, ROC-AUC, classifier
    steering). ``model_digits`` are the digits the MLPs are trained on and
    that the affine map, stitched-model accuracy and model steering use
    (default, when empty: ``pos | neg``); it must contain ``pos | neg``.
    """

    name: str
    pos: set[int]
    neg: set[int]
    model_digits: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.model_digits = self.model_digits or self.pos | self.neg
        missing = (self.pos | self.neg) - self.model_digits
        if missing:
            raise ValueError(
                f"{self.name}: model_digits must contain every probe digit "
                f"(missing {sorted(missing)})"
            )


@dataclass
class Params:
    folder_name: str
    src_layer_idx: int
    tgt_layer_idx: int
    device: torch.device
    experiment: Experiment
    src_model_seeds: list[int]
    tgt_model_seeds: list[int]
    src_model_data_seeds: list[int]
    tgt_model_data_seeds: list[int]
    A_data_seeds: list[int]
    src_clf_data_seeds: list[int]
    tgt_clf_data_seeds: list[int]
    centered: bool
    # Optional Parameters
    extra_maps: ExtraMapSpecs = field(default_factory=dict)
    a_fit: AFitSpec | None = None
    # MLP only: run folder whose trained models stage 1 copies instead of
    # training; '{experiment}' expands to the concept name, '{pair}' to the
    # <src>_<tgt> architecture pair.
    models_from: str | None = None

    def num_runs(self) -> int:
        return len(self.A_data_seeds)


@dataclass
class ResnetBundle:
    cut_idx: int
    samples: list[tuple[Path, bool]]
    labels: np.ndarray  # 1 = watermark, 0 = clean, per sample
    tok_probe_src: torch.Tensor  # (N_img, H*W, C) tokens, watermarked gtruck imgs
    tok_probe_tgt: torch.Tensor
    wm_mask_pos: np.ndarray  # (N_img, H*W) bool, covered under BOTH transforms
    wm_mask_neg: np.ndarray  # (N_img, H*W) bool, covered under NEITHER (neg pool)
    tok_afit_src: torch.Tensor  # (N, H*W, C) tokens on concept-neutral A-fit imgs
    tok_afit_tgt: torch.Tensor
    preds_src: torch.Tensor  # (N,) full-model top-1 class
    preds_tgt: torch.Tensor
    rank_src: torch.Tensor  # (N,) garbage-truck rank
    rank_tgt: torch.Tensor
    src_model: nn.Module
    tgt_model: nn.Module
    src_transform: Transform
    tgt_transform: Transform
    watermark: Image.Image
    steer_paths: list[Path]  # tow-truck val images (model steering)
    tok_tow_tgt: torch.Tensor | None  # (N, H*W, C) target tokens, clean tow-truck val
    tok_tow_tgt_wm: torch.Tensor | None  # same, watermark stamped
