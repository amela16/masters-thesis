"""Watermark loading, stamping, and cut-layer token-coverage geometry.

The ResNet concept is "watermark present". This module:

* loads the watermark PNG, which already carries its own alpha channel
  (:func:`load_watermark`);
* stamps it onto an image (:func:`apply_watermark`), matching the sizing /
  placement used everywhere in the experiment;
* replays the timm ``Resize`` + ``CenterCrop`` geometry to work out which
  cut-layer tokens the stamp covers (:func:`build_watermark_token_masks` and
  helpers) -- the labels for the token-level probe.

Ported from the thesis ``src/resnet/{add_logo_image,watermark_accuracy}.py`` and
the geometry half of ``src/resnet/resnet_utils.py``.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import get_args

import numpy as np
from PIL import Image

from mthesis.models.vision_models.resnet import (
    DEFAULT_MARGIN,
    DEFAULT_OPACITY,
    DEFAULT_POSITION,
    DEFAULT_SCALE,
    DEFAULT_WATERMARK,
    Transform,
    WatermarkPosition,
)
from mthesis.utils.paths import get_git_root

POSITIONS = get_args(WatermarkPosition)


# ---------------------------------------------------------------------------
# Loading + stamping
# ---------------------------------------------------------------------------


def watermark_path(name: str = DEFAULT_WATERMARK) -> Path:
    return get_git_root() / "data" / "images" / "ImageNet" / "watermarks" / name


def load_watermark(path: Path) -> Image.Image:
    """Load a watermark PNG that already carries its own alpha channel."""
    with Image.open(path) as image:
        return image.convert("RGBA")


def apply_watermark(
    img: Image.Image,
    watermark: Image.Image,
    scale: float = DEFAULT_SCALE,
    opacity: float = DEFAULT_OPACITY,
    position: WatermarkPosition = DEFAULT_POSITION,
    margin: float = DEFAULT_MARGIN,
) -> Image.Image:
    """Stamp ``watermark`` onto a copy of ``img`` and return it.

    The watermark is resized to ``scale * img_width`` (aspect preserved), placed
    at ``position`` with a ``margin`` inset, and alpha-composited at ``opacity``.
    """
    img = img.copy()
    img_w, img_h = img.size
    wm_w, wm_h = watermark.size

    nw = max(1, int(scale * img_w))
    nh = max(1, int(nw / wm_w * wm_h))
    watermark = watermark.resize((nw, nh))
    mark = watermark.split()[3]  # alpha channel

    inset = int(round(img_w * margin))
    x, y = _anchor(img_w, img_h, nw, nh, position, inset)
    img.paste(watermark, (x, y), mark.point(lambda i: opacity * i))
    return img


def _anchor(
    img_w: int, img_h: int, nw: int, nh: int, position: WatermarkPosition, inset: int
) -> tuple[int, int]:
    if position == "center":
        return (img_w - nw) // 2, (img_h - nh) // 2
    if position == "top-left":
        return inset, inset
    if position == "top-right":
        return img_w - nw - inset, inset
    if position == "bottom-left":
        return inset, img_h - nh - inset
    if position == "bottom-right":
        return img_w - nw - inset, img_h - nh - inset
    raise ValueError(f"Unknown watermark position '{position}'; expected {POSITIONS}.")


def stamp_args(
    scale: float = DEFAULT_SCALE,
    opacity: float = DEFAULT_OPACITY,
    position: WatermarkPosition = DEFAULT_POSITION,
    margin: float = DEFAULT_MARGIN,
) -> SimpleNamespace:
    """Bundle the stamp parameters (shared default across the ResNet pipeline)."""
    return SimpleNamespace(
        scale=scale, opacity=opacity, position=position, margin=margin
    )


# ---------------------------------------------------------------------------
# Token-coverage geometry (labels for the token-level probe)
# ---------------------------------------------------------------------------


def transform_resize_crop(
    transform: Transform, default_resize: int = 256, default_crop: int = 224
) -> tuple[int, int]:
    """Read ``(resize_shorter_side, crop_size)`` off a timm eval transform.

    timm's inference transform is ``Resize(size) -> CenterCrop(size) -> ToTensor
    -> Normalize``; falls back to the resnet18 defaults (256 / 224).
    """
    resize_size = crop_size = None
    for t in getattr(transform, "transforms", []):
        cls = type(t).__name__
        size = getattr(t, "size", None)
        if size is None:
            continue
        val = int(size) if isinstance(size, int) else int(min(size))
        if "CenterCrop" in cls:
            crop_size = val
        elif "Resize" in cls:
            resize_size = val
    return resize_size or default_resize, crop_size or default_crop


def watermark_box(
    img_w: int,
    img_h: int,
    wm_w: int,
    wm_h: int,
    scale: float,
    position: WatermarkPosition,
    margin: float,
) -> tuple[float, float, float, float]:
    """Watermark pixel box ``(x0, y0, x1, y1)`` in ORIGINAL image coordinates.

    Mirrors :func:`apply_watermark`'s sizing and placement exactly.
    """
    nw = max(1, int(scale * img_w))
    nh = max(1, int(nw / wm_w * wm_h))
    inset = int(round(img_w * margin))
    x, y = _anchor(img_w, img_h, nw, nh, position, inset)
    return float(x), float(y), float(x + nw), float(y + nh)


def _box_in_crop(
    box: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    resize_size: int,
    crop_size: int,
) -> tuple[float, float, float, float]:
    """Map an original-coords box through Resize(shorter=resize_size)+CenterCrop."""
    s = resize_size / min(img_w, img_h)
    off_x = (img_w * s - crop_size) / 2.0
    off_y = (img_h * s - crop_size) / 2.0
    x0, y0, x1, y1 = box

    def _clip(val: float) -> float:
        return min(max(val, 0.0), float(crop_size))

    return (
        _clip(x0 * s - off_x),
        _clip(y0 * s - off_y),
        _clip(x1 * s - off_x),
        _clip(y1 * s - off_y),
    )


def watermark_token_mask(
    img_w: int,
    img_h: int,
    wm_w: int,
    wm_h: int,
    grid_h: int,
    grid_w: int,
    resize_size: int,
    crop_size: int,
    scale: float,
    position: WatermarkPosition,
    margin: float,
    min_overlap: float = 0.0,
) -> np.ndarray:
    """``(grid_h*grid_w,)`` bool mask of tokens the watermark overlaps.

    Token order matches ``extract_token_acts`` (``(B, C, H, W).flatten(2)``):
    index = row * grid_w + col, row-major. A token is marked when its overlap
    with the box exceeds ``min_overlap * token_area`` (0 -> any overlap).
    """
    box = watermark_box(img_w, img_h, wm_w, wm_h, scale, position, margin)
    bx0, by0, bx1, by1 = _box_in_crop(box, img_w, img_h, resize_size, crop_size)
    if bx1 <= bx0 or by1 <= by0:  # box fell outside the crop
        return np.zeros(grid_h * grid_w, dtype=bool)
    cw, ch = crop_size / grid_w, crop_size / grid_h
    xs, ys = np.arange(grid_w + 1) * cw, np.arange(grid_h + 1) * ch
    ox = np.clip(np.minimum(xs[1:], bx1) - np.maximum(xs[:-1], bx0), 0.0, None)
    oy = np.clip(np.minimum(ys[1:], by1) - np.maximum(ys[:-1], by0), 0.0, None)
    overlap = oy[:, None] * ox[None, :]  # (grid_h, grid_w)
    return (overlap > min_overlap * (cw * ch)).reshape(-1)


def build_watermark_token_masks(
    samples: list[tuple[Path, bool]],
    watermark: Image.Image,
    transform: Transform,
    grid_hw: tuple[int, int],
    args: SimpleNamespace | None = None,
    min_overlap: float = 0.0,
) -> np.ndarray:
    """Per-sample token coverage mask, ``(N, grid_h*grid_w)`` bool.

    Clean samples (``do_stamp=False``) get an all-False row. Image sizes are
    read from the file header (no pixel decode).
    """
    args = args or stamp_args()
    wm_w, wm_h = watermark.size
    grid_h, grid_w = grid_hw
    resize_size, crop_size = transform_resize_crop(transform)
    masks = np.zeros((len(samples), grid_h * grid_w), dtype=bool)
    for i, (path, do_stamp) in enumerate(samples):
        if not do_stamp:
            continue
        with Image.open(path) as im:
            img_w, img_h = im.size
        masks[i] = watermark_token_mask(
            img_w,
            img_h,
            wm_w,
            wm_h,
            grid_h,
            grid_w,
            resize_size,
            crop_size,
            args.scale,
            args.position,
            args.margin,
            min_overlap,
        )
    return masks
