"""Concept-vector accuracy: scoring helpers and the stage end to end."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import mthesis.run.mlp.run_concept_vector_accuracy_mlp as stage_mod
from mthesis.experiments.concepts import MLP_CONCEPTS
from mthesis.metrics.probe_comparison.concept_vector_accuracy import (
    calibrate,
    classifier_metrics,
    midpoint_bias,
    scored_on,
)
from mthesis.models.vision_models.mlp import MLP
from mthesis.run.common.fit import fit_and_save_probes
from mthesis.run.common.stage import EndState
from mthesis.utils.params_io import load_params_from_json
from mthesis.utils.paths import extra_map_paths, get_run_paths
from mthesis.utils.save import save_affine_mapping
from test.test_mlp_pipeline_content import PARAMS, synthetic_mnist_loaders

X = np.array([[0.0], [1.0], [2.0], [3.0]])
Y = np.array([False, False, True, True])


def test_source_vectors_read_the_source_and_all_others_the_target() -> None:
    assert scored_on("v_S") == scored_on("vmean_S") == "source"
    assert scored_on("v_T") == scored_on("vmean_fwd_ortho") == "target"


def test_midpoint_bias_splits_the_projected_class_means() -> None:
    assert midpoint_bias(np.array([[2.0]]), X, Y) == pytest.approx([-3.0])


def test_calibrate_moves_only_diff_of_means_biases() -> None:
    v, b = np.array([[1.0]]), np.array([5.0])
    vectors = {"v_T": (v, b), "vmean_T": (v, np.zeros(1)), "vmean_S": (v, np.zeros(1))}
    acts = {"source": X + 10, "target": X}
    biases = {k: float(b[0]) for k, (_, b) in calibrate(vectors, acts, Y).items()}
    assert biases == pytest.approx({"v_T": 5.0, "vmean_T": -1.5, "vmean_S": -11.5})


def test_classifier_metrics_split_errors_by_class() -> None:
    accuracy, neg_as_pos, pos_as_neg, roc_auc = classifier_metrics(
        X, Y, np.array([[1.0]]), np.array([-0.5])
    )
    assert (accuracy, neg_as_pos, pos_as_neg, roc_auc) == (0.75, 0.5, 0.0, 1.0)


def write_run_folder(paths: dict[str, Path], dim: int) -> None:
    """Untrained models, probes fitted on noise and identity maps under the canonical names."""
    rng = np.random.default_rng(0)
    paths["src_model"].parent.mkdir(parents=True, exist_ok=True)
    for key in ("src_model", "tgt_model"):
        torch.save(MLP().state_dict(), paths[key])
    for role in ("src", "tgt"):
        fit_and_save_probes(
            rng.normal(size=(40, dim)),
            np.arange(40) % 2,
            paths[f"{role}_clf"],
            paths[f"{role}_vmean"],
        )
    for path in [paths["A_ortho"], paths["A_ls"], *extra_map_paths(paths).values()]:
        save_affine_mapping(torch.eye(dim), torch.zeros(dim), path)


def test_stage_scores_every_vector_of_both_models_on_every_condition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stage_mod, "get_mnist_loaders", synthetic_mnist_loaders)
    params_path = tmp_path / "params.json"
    params_path.write_text(json.dumps(PARAMS | {"folder_dir": "clever_hans"}))
    params = load_params_from_json(
        params_path, torch.device("cpu"), MLP_CONCEPTS["zero_vs_one"]
    )
    stage_params = stage_mod.ConceptVectorAccuracyMlpParameters(
        params_path=params_path,
        ckpts_root=tmp_path / "ckpts",
        clean_models_from=str(tmp_path / "clean" / "{pair}" / "{experiment}"),
        experiment="zero_vs_one",
        runs=[0],
    )
    ch = get_run_paths(params, stage_params.arch_key(), 0, stage_params.ckpts_root)
    clean_dir = stage_params.clean_run_dir("zero_vs_one", 0)
    write_run_folder(ch, dim=64)
    write_run_folder({k: clean_dir / p.name for k, p in ch.items()}, dim=64)

    result = stage_mod.ConceptVectorAccuracyMlpStage(params=stage_params).run()

    assert result.message.state is EndState.SUCCESS, result.message
    frame = pd.read_csv(
        ch["src_model"].parent.parent / "clever_hans" / "concept_accuracy.csv"
    )
    n_vectors = 4 + 4 * 3  # own probes + {v, vmean} x {fwd, geo} x {ortho, ls, random}
    assert len(frame) == 2 * n_vectors * 3
    assert set(frame["model"]) == {"clever_hans", "clean"}
    assert set(frame["condition"]) == {"clean", "stamped", "swapped"}
    metrics = frame[["accuracy", "neg_as_pos", "pos_as_neg", "roc_auc"]]
    assert metrics.apply(lambda c: c.between(0, 1)).all().all()
