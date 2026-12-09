"""Clever Hans stage: stamping, attribution of a corner-only model, and the stage end to end."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import mthesis.run.mlp.run_clever_hans_mlp as stage_mod
import mthesis.run.mlp.run_remove_clever_hans_mlp as remove_mod
from mthesis.experiments.concepts import MLP_CONCEPTS
from mthesis.explainable.mlp_clever_hans import (
    METHODS,
    SIDE,
    SQUARE,
    Method,
    behaviour_metrics,
    blank_inputs,
    condition_images,
    explain_image,
    first_per_digit,
    square_share,
)
from mthesis.metrics.steering.clever_hans_removal import removal_rows, select_alpha
from mthesis.models.vision_models.mlp import MLP
from mthesis.run.common.stage import EndState
from mthesis.utils.params_io import load_params_from_json
from mthesis.utils.paths import get_run_paths
from test.test_concept_vector_accuracy_mlp import write_run_folder
from test.test_mlp_pipeline_content import PARAMS, synthetic_mnist_loaders

ZERO_VS_ONE = MLP_CONCEPTS["zero_vs_one"]


def corner_model(digit: int) -> MLP:
    """An MLP whose ``digit`` logit is a chain of ReLUs over the square's pixels alone."""
    model = MLP(hidden_dims=(8, 4, 4))
    corner = [
        r * SIDE + c
        for r in range(SIDE - SQUARE, SIDE)
        for c in range(SIDE - SQUARE, SIDE)
    ]
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.layer1.weight[0, corner] = 1.0
        model.layer2.weight[0, 0] = 1.0
        model.layer3.weight[0, 0] = 1.0
        model.classifier.weight[digit, 0] = 1.0
    return model.eval()


def test_square_share_counts_only_positive_relevance_in_the_corner() -> None:
    heatmap = torch.zeros(SIDE, SIDE).numpy()
    heatmap[-SQUARE:, -SQUARE:] = 1.0
    heatmap[0, 0] = 3.0
    heatmap[1, 1] = -5.0
    assert square_share(heatmap) == pytest.approx(16 / 19)
    assert square_share(heatmap * 0) == 0.0


def test_blank_stamped_differs_from_blank_only_in_the_square() -> None:
    blank = blank_inputs()
    changed = blank["blank"] != blank["blank_stamped"]
    assert changed.sum().item() == SQUARE**2
    assert changed[0, 0, -SQUARE:, -SQUARE:].all()


def test_swapped_stamps_negatives_instead_of_positives() -> None:
    images = torch.zeros(4, 1, SIDE, SIDE)
    labels = torch.tensor([0, 1, 0, 1])
    sets = condition_images(images, labels, pos={1}, neg={0})
    corner = {k: v[:, 0, -1, -1] for k, v in sets.items()}
    assert corner["clean"].eq(0).all()
    assert corner["stamped"].tolist() == [0, 1, 0, 1]
    assert corner["swapped"].tolist() == [1, 0, 1, 0]


def test_behaviour_metrics_split_errors_by_class() -> None:
    labels = torch.tensor([6, 8, 1, 2])
    pred = torch.tensor([8, 8, 4, 1])
    metrics = behaviour_metrics(pred, labels, pos={6, 8}, neg={1, 2})
    assert metrics.model_dump() == {
        "accuracy": 0.25,
        "neg_as_pos": 0.0,
        "pos_as_neg": 0.0,
        "pos_correct": 1.0,
        "pos_true_correct": 0.5,
        "neg_correct": 0.5,
        "neg_true_correct": 0.0,
    }


def test_first_per_digit_keeps_dataset_order() -> None:
    labels = torch.tensor([1, 0, 1, 0, 1])
    assert first_per_digit(labels, {0, 1}, 2) == [1, 3, 0, 2]


@pytest.mark.parametrize("method", METHODS)
def test_corner_only_model_puts_all_relevance_in_the_square(method: Method) -> None:
    stamped = blank_inputs()["blank_stamped"]
    pred, explained = explain_image(corner_model(1), stamped, [0, 1], 16, seed=0)
    heatmap, _ = explained[method]
    assert pred == 1
    assert square_share(heatmap) == pytest.approx(1.0)


def write_models(path_for: dict[str, Path]) -> None:
    for path in path_for.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(MLP().state_dict(), path)


def test_stage_writes_every_table_and_a_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stage_mod, "get_mnist_loaders", synthetic_mnist_loaders)
    params_path = tmp_path / "params.json"
    params_path.write_text(json.dumps(PARAMS | {"folder_dir": "clever_hans"}))
    params = load_params_from_json(params_path, torch.device("cpu"), ZERO_VS_ONE)
    stage_params = stage_mod.CleverHansMlpParameters(
        params_path=params_path,
        ckpts_root=tmp_path / "ckpts",
        clean_models_from=str(tmp_path / "clean" / "{pair}" / "{experiment}"),
        experiment="zero_vs_one",
        n_per_digit=1,
        samples=8,
        runs=[0],
    )
    ch = get_run_paths(params, stage_params.arch_key(), 0, stage_params.ckpts_root)
    clean_dir = (
        tmp_path / "clean" / "mlp_128_64_32_mlp_128_64_32" / "zero_vs_one" / "run_0"
    )
    write_models(
        {
            "ch_source": ch["src_model"],
            "ch_target": ch["tgt_model"],
            "clean_source": clean_dir / "run_0_source.pth",
            "clean_target": clean_dir / "run_0_target.pth",
        }
    )

    result = stage_mod.CleverHansMlpStage(params=stage_params).run()

    assert result.message.state is EndState.SUCCESS, result.message
    out = ch["src_model"].parent.parent / "clever_hans"
    behaviour = pd.read_csv(out / "behaviour.csv")
    assert len(behaviour) == 4 * 3
    assert set(behaviour["condition"]) == {"clean", "stamped", "swapped"}
    blank = pd.read_csv(out / "blank.csv")
    assert set(blank["input"]) == {"blank", "blank_stamped"}
    heat = pd.read_csv(out / "heatmap_square.csv")
    assert len(heat) == 4 * 3 * 3
    assert heat["square_share"].between(0, 1).all()
    assert set(heat["kind"]) == {"pos", "neg", "blank"}
    assert (out / "heatmap_summary.csv").exists()
    assert (out / "run_0_heatmaps.png").exists()


def test_negative_alpha_turns_swapped_negatives_back() -> None:
    model = corner_model(1)
    clean = torch.zeros(4, 1, SIDE, SIDE)
    labels = torch.tensor([0, 1, 0, 1])
    unit_zero = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    rows = removal_rows(
        model,
        condition_images(clean, labels, pos={1}, neg={0}),
        labels,
        {"v": (unit_zero.numpy(), unit_zero[0].numpy())},
        alphas=np.array([0.0, -20.0]),
        layer_idx=3,
        digits=[0, 1],
        pos={1},
        neg={0},
        meta=("zero_vs_one", 0),
    )
    swapped = {r.alpha: r.neg_as_pos for r in rows if r.condition == "swapped"}
    assert swapped == {0.0: 1.0, -20.0: 0.0}


def test_remove_stage_writes_every_vector_for_every_condition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(remove_mod, "get_mnist_loaders", synthetic_mnist_loaders)
    params_path = tmp_path / "params.json"
    maps = {"random": {"type": "random", "seed": 0}, "identity": {"type": "identity"}}
    params_path.write_text(
        json.dumps(PARAMS | {"folder_dir": "clever_hans", "extra_maps": maps})
    )
    params = load_params_from_json(params_path, torch.device("cpu"), ZERO_VS_ONE)
    stage_params = remove_mod.RemoveCleverHansMlpParameters(
        params_path=params_path,
        ckpts_root=tmp_path / "ckpts",
        clean_models_from=str(tmp_path / "clean" / "{pair}" / "{experiment}"),
        experiment="zero_vs_one",
        runs=[0],
    )
    ch = get_run_paths(params, stage_params.arch_key(), 0, stage_params.ckpts_root)
    clean_dir = (
        tmp_path / "clean" / "mlp_128_64_32_mlp_128_64_32" / "zero_vs_one" / "run_0"
    )
    write_run_folder(ch, dim=64)
    write_models({"clean_source": clean_dir / "run_0_source.pth"})

    result = remove_mod.RemoveCleverHansMlpStage(params=stage_params).run()

    assert result.message.state is EndState.SUCCESS, result.message
    removal = pd.read_csv(ch["src_model"].parent.parent / "clever_hans" / "removal.csv")
    assert set(removal["condition"]) == {"clean", "stamped", "swapped"}
    assert set(removal["vector"]) == {
        "target_dom",
        "random",
        *(
            f"{s}_dom_fwd_{m}"
            for s in ("hans", "clean")
            for m in ("ortho", "ls", "identity")
        ),
        "vmean_T",
        *(f"vmean_fwd_{m}" for m in remove_mod.CONCEPT_MAPS),
    }
    assert removal["alpha"].min() < 0 < removal["alpha"].max()
    assert set(removal["split"]) == {"val", "test"}
    selected = pd.read_csv(
        ch["src_model"].parent.parent / "clever_hans" / "removal_selected.csv"
    )
    assert len(selected) == removal["vector"].nunique() * 3


def test_select_alpha_takes_the_val_best_alpha_and_reports_test() -> None:
    def row(split: str, alpha: float, accuracy: float) -> dict[str, object]:
        keys = {"concept": "c", "run": 0, "vector": "v", "condition": "clean"}
        return keys | {"split": split, "alpha": alpha, "accuracy": accuracy}

    frame = pd.DataFrame(
        [
            row("val", -2.0, 0.9),
            row("val", 1.0, 0.9),
            row("val", 3.0, 0.5),
            row("test", -2.0, 0.2),
            row("test", 1.0, 0.7),
            row("test", 3.0, 1.0),
        ]
    )
    selected = select_alpha(frame)
    assert selected[["alpha", "val_accuracy", "accuracy"]].to_numpy().tolist() == [
        [1.0, 0.9, 0.7]
    ]
