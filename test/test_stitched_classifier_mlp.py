"""Stitched-classifier stage end to end on identity maps between one model."""

import json
from pathlib import Path

import joblib
import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression

import mthesis.run.mlp.run_clever_hans_mlp as inputs_mod
import mthesis.run.mlp.run_stitched_classifier_mlp as stage_mod
from mthesis.experiments.concepts import MLP_CONCEPTS
from mthesis.explainable.mlp_clever_hans import METHODS
from mthesis.models.vision_models.mlp import MLP
from mthesis.run.common.stage import EndState
from mthesis.utils.params_io import load_params_from_json
from mthesis.utils.paths import get_run_paths
from test.test_mlp_pipeline_content import PARAMS, synthetic_mnist_loaders

DIM = 64  # width of the layer 2 cut


def write_run(paths: dict[str, Path], rng: np.random.Generator) -> None:
    """One model as source and target, identity maps, zero-bias vmean probes."""
    paths["src_model"].parent.mkdir(parents=True)
    state = MLP().state_dict()
    for key in ("src_model", "tgt_model"):
        torch.save(state, paths[key])
    clf = LogisticRegression().fit(rng.normal(size=(8, DIM)), [0, 1] * 4)
    for key in ("src_clf", "tgt_clf"):
        joblib.dump(clf, paths[key])
    for key in ("src_vmean", "tgt_vmean"):
        np.savez(paths[key], v=rng.normal(size=(1, DIM)), b=np.zeros(1))
    for key in [k for k in paths if k.startswith("A_")]:
        np.savez(paths[key], A=np.eye(DIM), b=np.zeros(DIM))


def test_identity_transfer_explains_like_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(inputs_mod, "get_mnist_loaders", synthetic_mnist_loaders)
    params_path = tmp_path / "params.json"
    params_path.write_text(json.dumps(PARAMS | {"folder_dir": "clever_hans"}))
    stage_params = stage_mod.StitchedClassifierMlpParameters(
        params_path=params_path,
        ckpts_root=tmp_path / "ckpts",
        experiment="zero_vs_one",
        n_per_digit=1,
        samples=8,
        runs=[0],
    )
    params = load_params_from_json(
        params_path, torch.device("cpu"), MLP_CONCEPTS["zero_vs_one"]
    )
    paths = get_run_paths(params, stage_params.arch_key(), 0, stage_params.ckpts_root)
    write_run(paths, np.random.default_rng(0))

    result = stage_mod.StitchedClassifierMlpStage(params=stage_params).run()

    assert result.message.state is EndState.SUCCESS, result.message
    out = paths["src_model"].parent.parent / "stitched_classifier"
    maps = np.load(out / "run_0_heatmaps.npz")
    assert list(maps["kinds"]) == ["neg", "pos", "blank"]
    for method in METHODS:
        for transfer in stage_mod.TRANSFERS:
            for name in stage_mod.map_names(paths):
                np.testing.assert_allclose(
                    maps[f"{transfer}_{name}_{method}"],
                    maps[f"src_{method}"],
                    atol=1e-5,
                )
            assert (out / f"run_0_{transfer}_{method}.png").exists()
