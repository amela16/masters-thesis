"""1000-class watermark shift: the sweep writes consistent shares and the plot renders them."""

import numpy as np
import pandas as pd
import pytest
import torch

from mthesis.models.vision_models.resnet import GARBAGE_TRUCK_IDX
from mthesis.run.resnet import run_watermark_all_classes as sweep
from mthesis.vis.confusion.plot_watermark_all_classes import (
    garbage_ranks,
    plot_watermark_all_classes,
    spread,
)
from test.resnet_fixtures import SyntheticImagenet, tiny_load_resnet

SCALES = [0.3, 0.9]


@pytest.fixture
def swept(tmp_path, monkeypatch) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = SyntheticImagenet(tmp_path / "imagenet")
    data.build()
    monkeypatch.setattr(sweep, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(sweep, "load_resnet", tiny_load_resnet)
    monkeypatch.setattr(sweep, "WATERMARK_PATH", data.watermark_path)
    out = tmp_path / "sweep" / "resnet18"
    sweep.main(
        sweep.WatermarkAllClassesParameters(
            scales=SCALES,
            image_root=data.imagenet_val_dir,
            output_dir=out,
            batch_size=3,
            num_workers=0,
        )
    )
    return pd.read_csv(out / "class_shift.csv"), pd.read_csv(
        out / "per_image_predictions.csv"
    )


def test_class_shift_matches_the_argmax(swept) -> None:
    shift, per_image = swept
    assert len(per_image) == 10  # 5 truck folders x 2 images
    assert len(shift) == 2 * len(SCALES) * 1000  # models x scales x classes
    sums = shift.groupby(["model", "scale"])
    np.testing.assert_allclose(sums["freq_wm"].sum(), 1.0)
    np.testing.assert_allclose(sums["prob_wm"].sum(), 1.0)
    np.testing.assert_allclose(sums["delta_freq"].sum(), 0.0, atol=1e-12)

    counts = per_image["target_wm_0.90"].value_counts(normalize=True)
    got = shift.query("model == 'target' and scale == 0.9").set_index("class_index")
    for index, share in counts.items():
        assert got.loc[index, "freq_wm"] == pytest.approx(share)
    clean = per_image["target_clean"].value_counts(normalize=True)
    assert got["freq_clean"].sum() == pytest.approx(clean.sum())


def test_plot_renders_every_model(tmp_path, swept) -> None:
    shift, _ = swept
    base = tmp_path / "sweep"
    path = plot_watermark_all_classes(["resnet18"], "freq", 3, base)
    assert path.stat().st_size > 0
    assert shift["model_name"].str.startswith("resnet18").all()


def test_garbage_rank_and_label_spread() -> None:
    deltas = pd.DataFrame({0.3: np.zeros(1000), 0.9: np.zeros(1000)})
    deltas.loc[GARBAGE_TRUCK_IDX] = [0.1, 0.0]
    deltas.loc[3, 0.9] = 0.2
    assert garbage_ranks(deltas).tolist() == [1, 2]
    assert spread([0.0, 0.01, 0.5], gap=0.1) == pytest.approx([-0.09, 0.01, 0.5])
