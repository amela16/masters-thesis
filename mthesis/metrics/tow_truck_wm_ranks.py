"""Clean vs. watermarked predictions on the tow-truck VALIDATION images.

Runs the pretrained source (``resnet18.a1_in1k``) and target
(``resnet18.tv_in1k``) models on every clean tow-truck validation image
(``data/images/ImageNet/imagenet_val/nologo/n04461696``) and on its watermarked
variant (default stamp: center, scale 0.35, opacity 0.5), then reports how the
predicted ranking moves:

* per image / model / condition: the top-10 predicted classes (rank 1..10, no
  probabilities) plus the ranks of the tow-truck (864) and garbage-truck (569)
  classes -> ``tow_truck_val_top10_ranks.csv``;
* per model / condition: the mean tow-truck and garbage-truck rank over all
  images -> ``tow_truck_val_mean_ranks.csv`` (also printed).

Run from the repo root::

    python -m mthesis.metrics.tow_truck_wm_ranks
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import pandas as pd
import torch
from loguru import logger
from PIL import Image
from timm.data import ImageNetInfo  # type:ignore

from mthesis.models.vision_models.resnet import (
    GARBAGE_TRUCK_IDX,
    SOURCE_MODEL,
    TARGET_MODEL,
    TOW_TRUCK_IDX,
    Transform,
    gtruck_rank_from_logits,
    load_resnet,
)
from mthesis.preprocess.apply_watermark import stamp_args
from mthesis.preprocess.compute_activations import _load_batch
from mthesis.preprocess.load_images import tow_truck_val_paths
from mthesis.utils.paths import get_git_root
from mthesis.utils.progress import track
from mthesis.utils.tables import table_text

TOP_K = 10


ModelRole = Literal["source", "target"]
MODELS: tuple[tuple[ModelRole, str], ...] = (
    ("source", SOURCE_MODEL),
    ("target", TARGET_MODEL),
)


def _class_label(info: ImageNetInfo, idx: int) -> str:
    return f"{info.index_to_description(idx).split(',')[0]} ({idx})"


@torch.no_grad()
def predict_rank_rows(
    model_role: ModelRole,
    model: torch.nn.Module,
    transform: Transform,
    paths: list[Path],
    do_stamp: bool,
    watermark: Image.Image,
    info: ImageNetInfo,
    device: torch.device,
    batch_size: int = 32,
) -> list[dict]:
    """One row per image: top-10 classes + tow/garbage-truck rank."""
    condition = "watermarked" if do_stamp else "clean"
    samples = [(p, do_stamp) for p in paths]
    args = stamp_args()
    rows = []
    for start in track(range(0, len(samples), batch_size), "Ranking batches"):
        chunk = samples[start : start + batch_size]
        logits = model(_load_batch(chunk, watermark, transform, args, device))
        top = logits.topk(TOP_K, dim=1).indices.cpu()
        tow_rank = gtruck_rank_from_logits(logits, TOW_TRUCK_IDX).cpu()
        gtruck_rank = gtruck_rank_from_logits(logits, GARBAGE_TRUCK_IDX).cpu()
        for j, (path, _) in enumerate(chunk):
            row = {
                "model": model_role,
                "condition": condition,
                "image": path.name,
                "tow_truck_rank": int(tow_rank[j]),
                "garbage_truck_rank": int(gtruck_rank[j]),
            }
            row.update(
                {
                    f"top{k}": _class_label(info, idx)
                    for k, idx in enumerate(top[j].tolist(), start=1)
                }
            )
            rows.append(row)
    return rows


def main(out_dir: Path | None = None, batch_size: int = 32) -> pd.DataFrame:
    from mthesis.preprocess.apply_watermark import load_watermark, watermark_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = out_dir or (get_git_root() / "ckpts" / "resnet" / "tow_truck_wm_ranks")
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = tow_truck_val_paths()
    logger.info(f"tow-truck validation images: {len(paths)}  (device: {device})")
    watermark = load_watermark(watermark_path())
    info = ImageNetInfo()

    rows: list[dict] = []
    for model_role, model_name in MODELS:
        model, transform = load_resnet(model_name, device)
        for do_stamp in (False, True):
            rows += predict_rank_rows(
                model_role,
                model,
                transform,
                paths,
                do_stamp,
                watermark,
                info,
                device,
                batch_size,
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "tow_truck_val_top10_ranks.csv", index=False)

    summary = (
        df.groupby(["model", "condition"], sort=False)[  # type:ignore
            ["tow_truck_rank", "garbage_truck_rank"]
        ]
        .mean()
        .rename(columns=lambda c: f"mean_{c}")  # type:ignore
        .reset_index()
    )
    summary.to_csv(out_dir / "tow_truck_val_mean_ranks.csv", index=False)
    logger.info(table_text(summary, "tow-truck val mean ranks"))
    logger.info(f"wrote {out_dir / 'tow_truck_val_top10_ranks.csv'}")
    logger.info(f"wrote {out_dir / 'tow_truck_val_mean_ranks.csv'}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    cli = parser.parse_args()
    main(cli.out_dir, cli.batch_size)
