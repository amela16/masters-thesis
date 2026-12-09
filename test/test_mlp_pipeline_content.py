"""Content-level regression test for the six MLP pipeline stages.

Runs train -> activations -> CAVs/affine maps -> metrics -> explain -> plots
in-process on a tiny synthetic MNIST stand-in, then digests every file the run
wrote. No dataset download, no cluster. From the repo root:

    pytest test/test_mlp_pipeline_content.py --record
    pytest test/test_mlp_pipeline_content.py
"""

import functools
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

import mthesis.explainable.mlp_zero_or_one_explanations as explain_engine
import mthesis.run.mlp.run_explainmethods_mlp as explain_mod
import mthesis.run.mlp.run_generate_activation_files_mlp as generate_mod
import mthesis.run.mlp.run_metrics_mlp as metrics_mod
import mthesis.run.mlp.run_metrics_plots_mlp as plots_mod
import mthesis.run.mlp.run_train_cavs_affinemaps_mlp as cavs_mod
import mthesis.run.mlp.run_train_mlp as train_mod
import mthesis.run.run_stitching as stitching_mod
from mthesis.preprocess.load_images import ArtifactDataset
from mthesis.run.common.stage import Stage
from test.artifact_digest import FileManifest, manifest_of
from test.golden_contract import GOLDEN_DIR, GoldenStore
from test.stable_numerics import use_stable_numerics

GOLDEN_PATH = GOLDEN_DIR / "mlp_pipeline_content.json"
# Every split needs more samples than the 64-wide probed layer, or the fits
# on it are rank-deficient and their results arbitrary.
PER_DIGIT = {"train": 200, "val": 50, "test": 50}
PARAMS = {
    "folder_dir": "content_test",
    "src_layer_idx": 2,
    "tgt_layer_idx": 2,
    "centered": False,
    "src_model_data_seeds": [42, 16],
    "tgt_model_data_seeds": [42, 16],
    "A_data_seeds": [42, 16],
    "src_clf_data_seeds": [42, 16],
    "tgt_clf_data_seeds": [42, 16],
    "src_model_seeds": [6322, 6322],
    "tgt_model_seeds": [2773, 2773],
    "extra_maps": {"random": {"type": "random", "seed": 0}},
}


def _digit_split(
    digits: set[int], n_per_digit: int, rng: np.random.Generator
) -> list[tuple[torch.Tensor, int]]:
    """Images shaped like MNIST tensors, with a per-digit offset so classes differ."""
    samples = []
    for digit in sorted(digits):
        for _ in range(n_per_digit):
            img = torch.from_numpy(
                rng.normal(0.5 * digit, 1.0, size=(1, 28, 28)).astype(np.float32)
            )
            samples.append((img, digit))
    return samples


def synthetic_mnist_loaders(
    params,
    seed: int = 42,
    data_path=None,
    train_loader_shuffle: bool = True,
    artifact: bool = False,
    batch_size: int = 128,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Drop-in for ``get_mnist_loaders``: same signature, tiny deterministic data."""
    rng = np.random.default_rng(seed)
    digits = params.experiment.model_digits
    pos = params.experiment.pos
    splits = [
        ArtifactDataset(
            _digit_split(digits, PER_DIGIT[name], rng), pos, apply_artifact=artifact
        )
        for name in ("train", "val", "test")
    ]
    train, val, test = splits
    return (
        DataLoader(train, batch_size=batch_size, shuffle=train_loader_shuffle),
        DataLoader(val, batch_size=batch_size, shuffle=False),
        DataLoader(test, batch_size=batch_size, shuffle=False),
    )


@pytest.fixture
def mlp_env(tmp_path, monkeypatch):
    """Route every MNIST call and the shared Pearson CSV into tmp_path."""
    use_stable_numerics(monkeypatch)
    for module in (train_mod, generate_mod, metrics_mod, explain_engine):
        monkeypatch.setattr(module, "get_mnist_loaders", synthetic_mnist_loaders)
    monkeypatch.setattr(
        train_mod, "train_mlp", functools.partial(train_mod.train_mlp, epochs=2)
    )
    monkeypatch.setattr(
        cavs_mod,
        "append_pearson_rows",
        functools.partial(
            cavs_mod.append_pearson_rows, csv_path=tmp_path / "pearson.csv"
        ),
    )
    params_path = tmp_path / "params.json"
    params_path.write_text(json.dumps(PARAMS))
    return {"params": params_path, "ckpts": tmp_path / "ckpts", "tmp": tmp_path}


@pytest.fixture(scope="session")
def manifest_store(pytestconfig: pytest.Config):
    store = GoldenStore(
        GOLDEN_PATH,
        FileManifest,
        bool(pytestconfig.getoption("--record")),
        tolerant=True,
    )
    yield store
    store.flush()


@pytest.mark.parametrize(
    "add_artifact",
    [
        pytest.param(False, id="plain", marks=pytest.mark.xdist_group("mlp-plain")),
        pytest.param(
            True, id="artifact", marks=pytest.mark.xdist_group("mlp-artifact")
        ),
    ],
)
def test_mlp_stages_content(mlp_env, manifest_store, add_artifact: bool) -> None:
    torch.manual_seed(0)
    common = {
        "params_path": mlp_env["params"],
        "experiment": "zero_vs_one",
        "ckpts_root": mlp_env["ckpts"],
        "src_arch": "mlp_128_64_32",
        "tgt_arch": "mlp_128_64_32",
    }

    stages: list[Stage] = [
        train_mod.TrainMlpStage(
            params=train_mod.TrainMlpParameters(**common, add_artifact=add_artifact)
        ),
        generate_mod.GenerateActivationsMlpStage(
            params=generate_mod.GenerateActivationsMlpParameters(
                **common, add_artifact=add_artifact
            )
        ),
        cavs_mod.TrainCavsAffineMapsMlpStage(
            params=cavs_mod.TrainCavsAffineMapsMlpParameters(**common)
        ),
        metrics_mod.MetricsMlpStage(
            params=metrics_mod.MetricsMlpParameters(**common, add_artifact=add_artifact)
        ),
        explain_mod.ExplainMethodsMlpStage(
            params=explain_mod.ExplainMethodsMlpParameters(
                **common,
                add_artifact=add_artifact,
                n_per_class=2,
                ig_steps=4,
                faith_steps=4,
            )
        ),
        plots_mod.MetricsPlotsMlpStage(
            params=plots_mod.MetricsPlotsMlpParameters(**common, splits=["val"])
        ),
    ]
    assert all(stage.run().ok for stage in stages)
    assert all(stage.run().cached for stage in stages)

    manifest_store.check(
        "artifact" if add_artifact else "plain",
        manifest_of(mlp_env["ckpts"], mlp_env["tmp"]),
    )


def test_stitching_reproduces_metrics_stage(mlp_env, monkeypatch) -> None:
    """The standalone stitching run matches the metrics stage on the same models and maps."""
    torch.manual_seed(0)
    common = {
        "params_path": mlp_env["params"],
        "experiment": "zero_vs_one",
        "ckpts_root": mlp_env["ckpts"],
        "src_arch": "mlp_128_64_32",
        "tgt_arch": "mlp_128_64_32",
    }
    stages: list[Stage] = [
        train_mod.TrainMlpStage(params=train_mod.TrainMlpParameters(**common)),
        generate_mod.GenerateActivationsMlpStage(
            params=generate_mod.GenerateActivationsMlpParameters(**common)
        ),
        cavs_mod.TrainCavsAffineMapsMlpStage(
            params=cavs_mod.TrainCavsAffineMapsMlpParameters(**common)
        ),
        metrics_mod.MetricsMlpStage(params=metrics_mod.MetricsMlpParameters(**common)),
    ]
    assert all(stage.run().ok for stage in stages)

    # The synthetic test split depends on the run's data seed, so run_0 (seed 42) is comparable.
    monkeypatch.setattr(
        stitching_mod,
        "mnist_test_loader",
        lambda experiment: synthetic_mnist_loaders(
            SimpleNamespace(experiment=experiment), seed=42
        )[2],
    )
    run_dir = (
        mlp_env["ckpts"]
        / "mlp"
        / "mlp_128_64_32_mlp_128_64_32"
        / "zero_vs_one"
        / "content_test"
        / "run_0"
    )
    expected = (run_dir / "run_0_stitching.csv").read_text()
    out = mlp_env["tmp"] / "stitching"
    stitching_mod.main(
        stitching_mod.StitchingParameters(
            mlp_roots=[mlp_env["ckpts"] / "mlp"],
            mlp_variants=["content_test"],
            resnet_roots=[],
            output_dir=out,
        )
    )
    assert (run_dir / "run_0_stitching.csv").read_text() == expected
    collected = pd.read_csv(out / "stitching_mlp.csv")
    assert sorted(collected["run"].unique()) == [0, 1]
