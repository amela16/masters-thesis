"""Reusable primitives for ResNet integrated-gradients explanations.

Used by mthesis.run.resnet.run_explainmethods_resnet (the pipeline's explanation
stage): a stitched probe-on-backbone classifier, original-image-frame
alignment of heatmaps across models with different eval preprocessing,
watermark-box bookkeeping, and the side-by-side heatmap panel plot.

The two timm models use different eval preprocessing (crop_pct 0.95 vs 0.875),
so raw input-tensor heatmaps are spatially misaligned between source and
target. Every heatmap is therefore mapped back through its model's
Resize+CenterCrop geometry into the ORIGINAL image frame and resampled onto a
common ``COMMON_HW`` grid before anything is compared or saved.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from mthesis.models.vision_models.resnet import Transform, run_stages, stages_upto
from mthesis.preprocess.apply_watermark import (
    stamp_args,
    transform_resize_crop,
    watermark_box,
)

# Side length of the common original-image-frame grid all heatmaps are
# compared and stored on.
COMMON_HW = 224

# ---------------------------------------------------------------------------
# Stitched classifier + frame alignment
# ---------------------------------------------------------------------------


class StitchedResnetClassifier(nn.Module):
    """ResNet front stages up to the cut layer with a probe stitched on top.

    Maps an input image to a scalar concept logit pooled over the per-token
    probe logits ``token_p(front(x)) @ v.T + b`` -- the probes are fit on
    individual cut-layer tokens (watermark-covered vs uncovered), so the
    image-level score answers "is any token watermarked?".

    Pooling: with ``tau=None`` the hard maximum (the scoring rule used
    elsewhere in the pipeline); with a float ``tau`` the smooth relaxation
    ``tau * logsumexp(logits / tau)``. Integrated gradients NEEDS the smooth
    version: the gradient of a hard max flows through exactly one token, and
    the argmax switches constantly along the IG path, so the 128-step Riemann
    sum cannot integrate it (completeness gaps in the thousands). The
    relaxation upper-bounds the max by at most ``tau * log(n_tokens)`` and
    converges to it as ``tau -> 0``. The backbone is shared (referenced, not
    copied) across the heads of one model.
    """

    def __init__(
        self,
        model: nn.Module,
        cut_layer: str,
        v: np.ndarray,
        b: np.ndarray,
        device: torch.device,
        tau: float | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.cut_layer = cut_layer
        self.tau = tau
        v_t = torch.as_tensor(v, dtype=torch.float32).reshape(1, -1)
        b_t = torch.as_tensor(b, dtype=torch.float32).reshape(1)
        self.head = nn.Linear(v_t.shape[1], 1)
        with torch.no_grad():
            self.head.weight.copy_(v_t)
            self.head.bias.copy_(b_t)
        self.head.to(device)
        self.eval()

    def token_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Per-token probe logits, shape ``(B, H*W)``."""
        feats = run_stages(self.model, x, stages_upto(self.cut_layer))
        tokens = feats.flatten(2).transpose(1, 2)  # (B, H*W, C)
        return self.head(tokens).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.token_logits(x)
        if self.tau is None:
            return logits.amax(dim=1)  # (B,) concept logit
        return self.tau * torch.logsumexp(logits / self.tau, dim=1)


def heatmap_to_common_frame(
    hm: torch.Tensor,
    img_w: int,
    img_h: int,
    transform: Transform,
    common: int = COMMON_HW,
) -> torch.Tensor:
    """Map an input-tensor heatmap back to the original image frame.

    Undoes the model's ``Resize(shorter=resize_size) -> CenterCrop(crop_size)``
    geometry: the ``(crop, crop)`` heatmap is pasted at the crop offset inside
    the resized-image canvas (pixels outside the crop carry zero attribution),
    then the canvas is resampled to a ``(common, common)`` grid. The aspect
    distortion of that last resize is identical for source and target on the
    same image, so common-frame heatmaps are pixel-aligned across models.
    """
    resize_size, crop_size = transform_resize_crop(transform)
    s = resize_size / min(img_w, img_h)
    rw, rh = round(img_w * s), round(img_h * s)
    off_x, off_y = (rw - crop_size) // 2, (rh - crop_size) // 2

    canvas = torch.zeros(rh, rw, device=hm.device, dtype=hm.dtype)
    canvas[off_y : off_y + crop_size, off_x : off_x + crop_size] = hm
    return F.interpolate(
        canvas[None, None], size=(common, common), mode="bilinear", antialias=True
    )[0, 0]


def image_to_common_frame(img: Image.Image, common: int = COMMON_HW) -> np.ndarray:
    """Original image resampled onto the common grid (for the input panels)."""
    return np.asarray(img.resize((common, common), Image.BILINEAR))  # type: ignore


def watermark_box_common(
    img_w: int,
    img_h: int,
    watermark: Image.Image,
    common: int = COMMON_HW,
    args: SimpleNamespace | None = None,
) -> tuple[int, int, int, int]:
    """Watermark box ``(x0, y0, x1, y1)`` on the common grid.

    ``args`` must match whatever stamp params were actually used to produce
    the watermarked image (``stamp_args()`` default otherwise), or the box
    won't line up with where the watermark actually landed.
    """
    args = args or stamp_args()
    wm_w, wm_h = watermark.size
    x0, y0, x1, y1 = watermark_box(
        img_w, img_h, wm_w, wm_h, args.scale, args.position, args.margin
    )
    sx, sy = common / img_w, common / img_h
    return int(x0 * sx), int(y0 * sy), int(np.ceil(x1 * sx)), int(np.ceil(y1 * sy))


def watermark_mass_fraction(hm: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Share of total |attribution| that falls inside the watermark box."""
    x0, y0, x1, y1 = box
    total = float(np.abs(hm).sum())
    if total == 0.0:
        return 0.0
    return float(np.abs(hm[y0:y1, x0:x1]).sum()) / total


def plot_heatmap_row(
    image: np.ndarray,
    heatmaps: dict[str, np.ndarray],
    title: str,
    save_path: Path,
) -> None:
    """Input image + one common-frame IG heatmap per head, per-panel scale.

    Each head gets its own symmetric vmin/vmax and colorbar: heads like the
    geo-transferred maps through ill-conditioned ``A`` can be 100-1000x
    larger in magnitude than src/tgt, and a shared scale washes those out to
    near-white. Per-panel scaling trades cross-head magnitude comparability
    for actually seeing structure in every panel.
    """
    ncols = 1 + len(heatmaps)
    fig, axes = plt.subplots(1, ncols, figsize=(2.0 * ncols, 2.6))

    axes[0].imshow(image)
    axes[0].set_title(title, fontsize=9)

    # RdBu_r is a CVD-safe diverging map with a neutral midpoint at 0
    # attribution.
    for ax, (name, hm) in zip(axes[1:], heatmaps.items(), strict=False):
        vmax = float(np.abs(hm).max()) or 1.0
        im = ax.imshow(hm, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(name, fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.8)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
