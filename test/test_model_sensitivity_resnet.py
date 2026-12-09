"""Watermark prediction shift and steering sensitivity: rows are what they claim, and the stages write their figures."""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn
from torchvision.datasets.folder import default_loader

from mthesis.models.vision_models.resnet import (
    TRUCK_CLASSES_WNID,
    TRUCK_SUBSET_IDX,
    Transform,
)
from mthesis.preprocess.apply_watermark import apply_watermark, stamp_args
from mthesis.run.resnet import run_steering_sensitivity_resnet as steering_sensitivity
from mthesis.run.resnet.run_explainmethods_resnet import WATERMARK_ARGS
from mthesis.run.resnet.run_steered_heatmaps_resnet import TruckClass, val_images
from mthesis.run.resnet.run_steering_sensitivity_resnet import (
    CSV_COLS as STEERING_COLS,
)
from mthesis.run.resnet.run_steering_sensitivity_resnet import (
    Tokens,
    plot_steering_sensitivity,
    steering_rows,
)
from mthesis.run.resnet.run_watermark_sensitivity_resnet import (
    delta_frequencies,
    plot_delta_frequency,
    prediction_rows,
)
from test.resnet_fixtures import CHANNELS, SyntheticImagenet, tiny_load_resnet

CPU = torch.device("cpu")
STRENGTHS = [-1.0, -0.5, 0.0, 0.5, 1.0]


@pytest.fixture
def imagenet(tmp_path) -> SyntheticImagenet:
    data = SyntheticImagenet(tmp_path / "imagenet")
    data.build()
    return data


def _images(imagenet: SyntheticImagenet):
    return val_images(imagenet.imagenet_val_dir, ["tow_truck", "pickup"], max_images=2)


def test_prediction_rows_and_plot(tmp_path, imagenet) -> None:
    images = _images(imagenet)
    classes: list[TruckClass] = ["tow_truck", "pickup"]
    model, transform = tiny_load_resnet("target", CPU)
    watermark = Image.open(imagenet.watermark_path)
    df = prediction_rows(
        model, transform, images, classes, [0.3, 0.9], watermark, 3, CPU
    )
    df.insert(0, "model_name", "tiny_target")

    assert len(df) == len(images) * 2  # images x scales
    assert set(df["pred_clean"]) | set(df["pred_wm"]) <= set(classes)
    # The clean prediction does not depend on the scale.
    assert (df.groupby("image")["pred_clean"].nunique() == 1).all()  # noqa: PD101

    deltas = delta_frequencies(df, classes)
    assert len(deltas) == 2 * len(classes)  # scales x classes
    # Shares sum to one clean and watermarked, so their changes cancel.
    np.testing.assert_allclose(
        deltas.groupby("scale")["delta_freq"].sum(), 0.0, atol=1e-12
    )
    part = df[df["scale"] == 0.9]
    expected = (part["pred_wm"] == "pickup").mean() - (
        part["pred_clean"] == "pickup"
    ).mean()
    got = deltas.query("scale == 0.9 and image_class == 'pickup'")
    assert got["delta_freq"].item() == pytest.approx(expected)

    path = tmp_path / "delta_prediction_frequency_scale_sweep.png"
    plot_delta_frequency(df, classes, path)
    assert path.stat().st_size > 0


def _steer(imagenet, directions, tokens: Tokens = "covered") -> pd.DataFrame:
    model, transform = tiny_load_resnet("target", CPU)
    return steering_rows(
        model,
        transform,
        directions,
        STRENGTHS,
        _images(imagenet),
        "layer3",
        tokens,
        Image.open(imagenet.watermark_path),
        CPU,
    )


def _tiny_target() -> tuple[nn.Module, Transform]:
    return tiny_load_resnet("target", CPU)


def _plain_rank(imagenet, image_class: str, image: str, watermarked: bool) -> int:
    model, transform = _tiny_target()
    wnid = TRUCK_CLASSES_WNID[image_class][1]
    img = default_loader(str(imagenet.imagenet_val_dir / wnid / image))
    if watermarked:
        img = apply_watermark(
            img, Image.open(imagenet.watermark_path), **vars(WATERMARK_ARGS)
        )
    with torch.no_grad():
        logits = model(transform(img)[None])[0]
    own = logits[TRUCK_CLASSES_WNID[image_class][0]]
    return int((logits[TRUCK_SUBSET_IDX] > own).sum()) + 1


def test_zero_direction_keeps_the_plain_ranks(imagenet) -> None:
    df = _steer(imagenet, {"zero": np.zeros(CHANNELS[3])})

    assert list(df.columns) == STEERING_COLS
    assert len(df) == len(_images(imagenet)) * (len(STRENGTHS) + 1)
    assert set(df.loc[df["strength"] < 0, "variant"]) == {"wm"}
    assert set(df.loc[df["strength"] > 0, "variant"]) == {"clean"}
    ranks = df.groupby(["image_class", "image", "variant"])["rank"]
    assert (ranks.nunique() == 1).all()  # noqa: PD101
    for row in ranks.first().reset_index().itertuples():
        watermarked = row.variant == "wm"
        expected = _plain_rank(
            imagenet, str(row.image_class), str(row.image), watermarked
        )
        assert row.rank == expected


def test_steering_moves_ranks_and_tokens_matter(
    tmp_path, imagenet, monkeypatch
) -> None:
    # At the pipeline scale the fixture's square watermark covers every token.
    small = stamp_args(scale=0.3, opacity=0.5, position="center", margin=0.0)
    monkeypatch.setattr(steering_sensitivity, "WATERMARK_ARGS", small)
    rng = np.random.default_rng(0)
    directions = {
        name: rng.random(CHANNELS[3]) for name in ("vmean_T", "vmean_fwd_ortho")
    }
    covered = _steer(imagenet, directions)
    every = _steer(imagenet, directions, tokens="all")

    assert covered["rank"].between(1, 5).all()
    unsteered = covered["strength"] == 0
    pd.testing.assert_frame_equal(covered[unsteered], every[unsteered])
    assert (covered["rank"] != every["rank"]).any()
    per_strength = covered[covered["variant"] == "clean"].groupby("strength")["rank"]
    assert np.ptp(per_strength.mean()) > 0

    plot_steering_sensitivity(
        covered, "rank", "rank", (0.8, 5.2), "test", tmp_path / "steering.png"
    )
    assert (tmp_path / "steering.png").stat().st_size > 0
