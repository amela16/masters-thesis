"""Stage 1 with ``models_from``: copy another run folder's models instead of training."""

import json
from pathlib import Path

import pytest
import torch

import mthesis.run.mlp.run_train_mlp as train_mod
from mthesis.config import Params
from mthesis.experiments.concepts import MLP_CONCEPTS
from mthesis.models.vision_models.mlp import MLP
from mthesis.utils.params_io import load_params_from_json, save_run_config

DIMS = (128, 64, 32)
CFG = {
    "folder_dir": "vary_data_fix_models",
    "src_layer_idx": 2,
    "tgt_layer_idx": 2,
    "centered": False,
    "src_model_data_seeds": [42],
    "tgt_model_data_seeds": [42],
    "A_data_seeds": [42],
    "src_clf_data_seeds": [42],
    "tgt_clf_data_seeds": [42],
    "src_model_seeds": [6322],
    "tgt_model_seeds": [2773],
}


def load(tmp_path: Path, **overrides: object) -> Params:
    path = tmp_path / "params.json"
    path.write_text(json.dumps(CFG | overrides))
    return load_params_from_json(path, torch.device("cpu"), MLP_CONCEPTS["zero_vs_one"])


def train_run(params: Params, root: Path) -> dict[str, Path]:
    return train_mod.train_run(0, params, DIMS, DIMS, root, False, "mlp/pair")


@pytest.fixture
def source_run(tmp_path: Path) -> Path:
    """A layer-2 run folder holding saved models, as stage 1 leaves it."""
    run_dir = (
        tmp_path / "idx2" / "pair" / "zero_vs_one" / "vary_data_fix_models" / "run_0"
    )
    save_run_config(load(tmp_path), 0, run_dir, "run_0_config.json")
    for role in ("source", "target"):
        torch.save(MLP(hidden_dims=DIMS).state_dict(), run_dir / f"run_0_{role}.pth")
    return run_dir


@pytest.fixture(autouse=True)
def no_training(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(**_: object) -> None:
        raise AssertionError("trained instead of copying")

    monkeypatch.setattr(train_mod, "train_mlp", fail)


def idx3(tmp_path: Path, **overrides: object) -> Params:
    template = str(
        tmp_path / "idx2" / "{pair}" / "{experiment}" / "vary_data_fix_models"
    )
    return load(
        tmp_path,
        folder_dir="idx3",
        src_layer_idx=3,
        tgt_layer_idx=3,
        models_from=template,
        **overrides,
    )


def test_copies_both_models_and_records_the_origin(
    tmp_path: Path, source_run: Path
) -> None:
    paths = train_run(idx3(tmp_path), tmp_path / "out")

    for role, key in (("source", "src_model"), ("target", "tgt_model")):
        assert (
            paths[key].read_bytes() == (source_run / f"run_0_{role}.pth").read_bytes()
        )
    run_cfg = json.loads((paths["src_model"].parent / "run_0_config.json").read_text())
    assert run_cfg["src_layer_idx"] == 3
    assert run_cfg["models_from"].endswith("{pair}/{experiment}/vary_data_fix_models")


def test_refuses_models_trained_with_other_seeds(
    tmp_path: Path, source_run: Path
) -> None:
    with pytest.raises(ValueError, match="other seeds"):
        train_run(idx3(tmp_path, tgt_model_seeds=[1]), tmp_path / "out")


def test_refuses_models_of_another_architecture(
    tmp_path: Path, source_run: Path
) -> None:
    with pytest.raises(ValueError, match="hidden_dims"):
        train_mod.train_run(
            0, idx3(tmp_path), (64, 32, 16), DIMS, tmp_path / "out", False, "mlp/pair"
        )
