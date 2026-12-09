"""Steered heatmaps: a zero shift is the plain model, steering moves logit and heatmap."""

import numpy as np
import pytest
import torch
from PIL import Image

from mthesis.models.vision_models.resnet import TOW_TRUCK_IDX
from mthesis.run.resnet.run_steered_heatmaps_resnet import (
    Method,
    SteeredClassLogit,
    explain_images,
    steering_offset,
    val_images,
)
from test.resnet_fixtures import CHANNELS, SyntheticImagenet, tiny_load_resnet

CPU = torch.device("cpu")
LAYER3_WIDTH = CHANNELS[3]


def test_zero_shift_is_the_plain_model() -> None:
    model, _ = tiny_load_resnet("target", CPU)
    head = SteeredClassLogit(model, "layer3", torch.zeros(LAYER3_WIDTH), TOW_TRUCK_IDX)
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(head(x), model(x)[:, TOW_TRUCK_IDX])


def test_offset_is_alpha_times_unit_direction() -> None:
    offset = steering_offset(np.array([3.0, 4.0]), alpha=2.0)
    torch.testing.assert_close(offset, torch.tensor([1.2, 1.6]))


@pytest.mark.parametrize("method", ["lrp", "ig", "shap"])
def test_explain_images_end_to_end(tmp_path, method: Method) -> None:
    imagenet = SyntheticImagenet(tmp_path / "imagenet")
    imagenet.build()
    model, transform = tiny_load_resnet("target", CPU)
    rng = np.random.default_rng(0)
    directions = {
        name: rng.random(LAYER3_WIDTH) for name in ("vmean_T", "vmean_fwd_ortho")
    }
    images = val_images(
        imagenet.imagenet_val_dir, ["tow_truck", "pickup"], max_images=1
    )
    out_dir = tmp_path / "out"

    explain_images(
        model,
        transform,
        directions,
        [2.0, 8.0],
        images,
        ["clean", "wm"],
        "layer3",
        "tow_truck",
        method,
        Image.open(imagenet.watermark_path),
        out_dir,
    )

    npz = np.load(out_dir / "heatmaps.npz")
    np.testing.assert_array_equal(npz["variants"], ["clean", "wm", "clean", "wm"])
    np.testing.assert_array_equal(npz["alphas"][:2], [[0, 2, 8], [0, -2, -8]])
    hm_t, hm_o = npz["heatmap_vmean_T"], npz["heatmap_vmean_fwd_ortho"]
    assert hm_t.shape == (4, 3, 224, 224)
    np.testing.assert_array_equal(hm_t[:, 0], hm_o[:, 0])  # shared unsteered column
    assert not np.allclose(hm_t[0, 0], hm_t[1, 0])  # the watermark changes the input
    assert not np.allclose(hm_t[:, 0], hm_t[:, 2])
    logits = npz["logit_vmean_T"]
    assert not np.allclose(logits[:, 0], logits[:, 2])
    assert npz["top1_vmean_T"].shape == (4, 3)
    ranks, probs = npz["gtruck_rank_vmean_T"], npz["gtruck_prob_vmean_T"]
    assert ranks.min() >= 1 and ranks.max() <= 1000
    assert ((probs > 0) & (probs < 1)).all()
    pngs = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*.png"))
    assert pngs == [
        f"{d}/{c}_val_0.png"
        for d in ("vmean_T", "vmean_fwd_ortho")
        for c in ("pickup", "tow_truck")
    ]
