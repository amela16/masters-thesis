"""One-off: turn the raw watermark photo into a keyed RGBA PNG.

The ResNet experiment stamps ``data/images/ImageNet/watermarks/watermark_rgba.png`` onto clean
garbage-truck images. This script builds that PNG from the raw
``data/images/ImageNet/watermarks/watermark.jpg`` by keeping only the yellow->green pixels of
the logo (the recycling arrows) and making everything else transparent, so the
stamp is the logo shape rather than a rectangle.

Run once before the ResNet experiment::

    python -m mthesis.preprocess.convert_watermark_to_rgba

Ported from the thesis ``src/preprocess/watermark_to_rgba.py``. At runtime the
alpha is further keyed by luminance in
:func:`mthesis.preprocess.apply_watermark.load_watermark`.
"""

from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image

from mthesis.utils.paths import get_git_root

# PIL HSV: H, S, V all 0-255. Red=0, yellow~=42, green~=85, blue~=170.
H_MIN, H_MAX = 28, 105  # yellow through green
S_MIN = 60  # drop washed-out / gray pixels
V_MIN = 50  # drop near-black pixels


def convert_watermark_to_rgba(src: Path | None = None, dst: Path | None = None) -> Path:
    """Key the raw watermark to RGBA, keeping only yellow->green pixels.

    Args:
        src: raw watermark image (default ``data/images/ImageNet/watermarks/watermark.jpg``).
        dst: output PNG (default ``data/images/ImageNet/watermarks/watermark_rgba.png``).

    Returns:
        The written ``dst`` path.
    """
    wm_dir = get_git_root() / "data" / "images" / "ImageNet" / "watermarks"
    src = src or wm_dir / "watermark.jpg"
    dst = dst or wm_dir / "watermark_rgba.png"

    rgb = Image.open(src).convert("RGB")
    hsv = np.asarray(rgb.convert("HSV"))
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    keep = (h >= H_MIN) & (h <= H_MAX) & (s >= S_MIN) & (v >= V_MIN)

    rgba = np.dstack([np.asarray(rgb), np.where(keep, 255, 0).astype(np.uint8)])
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(dst)
    logger.info(f"wrote {dst}: kept {int(keep.sum())} / {keep.size} pixels")
    return dst


if __name__ == "__main__":
    convert_watermark_to_rgba()
