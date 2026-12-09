"""LRP stage on the native and stitched transferred heads, end to end on identity maps."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import mthesis.explainable.mlp_zero_or_one_explanations as engine_mod
import mthesis.run.mlp.run_lrp_mlp as stage_mod
from mthesis.experiments.concepts import MLP_CONCEPTS
from mthesis.explainable.mlp_clever_hans import attribute
from mthesis.run.common.stage import EndState
from mthesis.utils.params_io import load_params_from_json
from mthesis.utils.paths import get_run_paths
from test.test_mlp_pipeline_content import PARAMS, PER_DIGIT, synthetic_mnist_loaders
from test.test_stitched_classifier_mlp import write_run

PAIR = "pair"


def _run_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_per_class: int | None
) -> tuple[Path, Path]:
    """Run the stage on one synthetic zero_vs_one run; (run out dir, summary dir)."""
    monkeypatch.setattr(engine_mod, "get_mnist_loaders", synthetic_mnist_loaders)
    monkeypatch.setattr(stage_mod, "get_mnist_loaders", synthetic_mnist_loaders)
    params_path = tmp_path / "params.json"
    params_path.write_text(json.dumps(PARAMS))
    stage_params = stage_mod.LrpMlpParameters(
        root=tmp_path / "ckpts",
        pair=PAIR,
        params_path=params_path,
        experiment="zero_vs_one",
        n_per_class=n_per_class,
        runs=[0],
    )
    params = load_params_from_json(
        params_path, torch.device("cpu"), MLP_CONCEPTS["zero_vs_one"]
    )
    paths = get_run_paths(params, PAIR, 0, stage_params.root)
    write_run(paths, np.random.default_rng(0))

    result = stage_mod.LrpMlpStage(params=stage_params).run()

    assert result.message.state is EndState.SUCCESS, result.message
    run_dir = paths["src_model"].parent
    return run_dir / stage_params.out_name(), run_dir.parent / stage_params.out_name()


def test_writes_one_heatmap_per_head_and_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, summary_dir = _run_stage(tmp_path, monkeypatch, n_per_class=1)

    assert out.name == "lrp"
    maps = np.load(out / "heatmaps.npz")
    assert len(maps["labels"]) == 2
    for head in stage_mod.HEADS:
        assert maps[f"heatmap_{head}"].shape == (2, 28, 28)
        assert maps[f"logit_{head}"].shape == (2,)
    for head in ("v_S", "v_T", "v_fwd_ortho", "v_fwd_ls"):
        assert maps[f"threshold_{head}"] == 0.0
    assert len(list(out.glob("img*_digit*.png"))) == 2
    sims = pd.read_csv(out / "heatmap_cosine_sims.csv")
    assert len(sims) == 2 * len(stage_mod.PAIRS)
    summary = pd.read_csv(summary_dir / "heatmap_cosine_sims_summary.csv")
    assert list(summary["pair"]) == [f"{a}_vs_{b}" for a, b in stage_mod.PAIRS]


def test_identity_maps_reproduce_the_source_heatmaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # write_run: one model and probe for both sides, identity maps, but two vmeans.
    out, _ = _run_stage(tmp_path, monkeypatch, n_per_class=1)

    sims = pd.read_csv(out / "heatmap_cosine_sims.csv")
    pairs = ["v_S_vs_v_T", "v_S_vs_v_fwd_ortho", "vmean_S_vs_vmean_fwd_ls"]
    same = sims[sims["pair"].isin(pairs)]
    assert len(same) == 2 * len(pairs)
    np.testing.assert_allclose(same[["cosine_sim", "spearman"]], 1.0, atol=1e-6)


def test_whole_test_set_skips_the_pngs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, summary_dir = _run_stage(tmp_path, monkeypatch, n_per_class=None)

    assert out.name == "lrp_testset"
    maps = np.load(out / "heatmaps.npz")
    assert len(maps["labels"]) == 2 * PER_DIGIT["test"]
    assert not list(out.glob("*.png"))
    summary = pd.read_csv(summary_dir / "heatmap_cosine_sims_summary.csv")
    assert (summary["n"] == 2 * PER_DIGIT["test"]).all()


def test_batched_lrp_matches_one_image_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, _ = _run_stage(tmp_path, monkeypatch, n_per_class=None)
    params = load_params_from_json(
        tmp_path / "params.json", torch.device("cpu"), MLP_CONCEPTS["zero_vs_one"]
    )
    paths = get_run_paths(params, PAIR, 0, tmp_path / "ckpts")
    head = stage_mod.build_heads(params, paths)["v_fwd_ls"]
    maps = np.load(out / "heatmaps.npz")
    images = torch.from_numpy(maps["images"][:5])

    single = [attribute("lrp", head, x.unsqueeze(0), 1, 0)[0] for x in images]

    np.testing.assert_allclose(
        maps["heatmap_v_fwd_ls"][:5], np.stack(single), rtol=1e-5, atol=1e-7
    )
