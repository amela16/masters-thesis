r"""Steer the source MLP along its own concept vectors.

The own-model reference for the target-model steering of ``run_metrics_mlp``:
the same alpha sweep, run on the source model at the source layer along the
source-space directions v_S, vmean_S and a norm-matched random v_S_random, so
no affine map is involved. For every source/target pair folder under ``root``
and every run, writes next to the target sweep:

    run_<i>_<experiment>_model_steering_source.npz

Needs the source model, probe and vmean of each run (stages 1-3), so it runs
where those ran (the cluster).
"""

from pathlib import Path

import numpy as np
from loguru import logger
from pydantic import field_validator

from mthesis.experiments.concepts import MLP_CONCEPTS as EXPERIMENTS
from mthesis.metrics.steering.model_steering import (
    compute_model_steering,
    save_steering_npz,
)
from mthesis.preprocess.load_images import get_mnist_loaders
from mthesis.run.common.cli import CliParameters, run_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.config import RANDOM_BASELINE_SEED
from mthesis.transfer.concept_vectors import ConceptVector, random_probe_like
from mthesis.utils.loaders import load_classifier
from mthesis.utils.params_io import load_params_from_json
from mthesis.utils.paths import get_files_dir, get_run_paths


class SourceModelSteeringMlpParameters(CliParameters):
    root: Path = Path("ckpts/mlp_idx2")
    """Checkpoint root holding one <src>_<tgt> folder per architecture pair."""
    params_path: Path = Path("params/mlp/vary_data_fix_models.json")
    """Params JSON the runs under root were produced with (run folder, layer, seeds)."""
    experiment: str = "all"
    """Binary concept to run (see mthesis.experiments.concepts), or 'all'."""

    @field_validator("experiment")
    @classmethod
    def _known_experiment(cls, experiment: str) -> str:
        if experiment != "all" and experiment not in EXPERIMENTS:
            raise ValueError(f"must be 'all' or one of {list(EXPERIMENTS)}")
        return experiment


def source_vectors(paths: dict[str, Path]) -> dict[str, ConceptVector]:
    """v_S, vmean_S and a norm-matched random v_S_random."""
    clf = load_classifier(classifier_path=paths["src_clf"])
    v_S, b_S = clf.coef_, np.asarray(clf.intercept_)
    vmean = np.load(paths["src_vmean"])
    return {
        "v_S": (v_S, b_S),
        "vmean_S": (vmean["v"], vmean["b"]),
        "v_S_random": random_probe_like(v_S, b_S, seed=RANDOM_BASELINE_SEED),
    }


def main(args: SourceModelSteeringMlpParameters) -> None:
    """Source-model steering for every pair and run under root."""
    names = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    pairs = sorted(
        p
        for p in args.root.iterdir()
        if p.is_dir() and not p.name.endswith("_normalized")
    )
    for name in names:
        params = load_params_from_json(
            args.params_path, device=DEVICE, experiment=EXPERIMENTS[name]
        )
        # Only the test split is steered, and it does not depend on the seed.
        mnist_loaders = get_mnist_loaders(params=params, train_loader_shuffle=False)
        for pair in pairs:
            if not get_files_dir(params, pair.name, args.root).is_dir():
                logger.warning(
                    f"[{name}] no {params.folder_name} under {pair}; skipping"
                )
                continue
            for run_idx in range(params.num_runs()):
                logger.info(f"=== [{name}] {pair.name} run {run_idx} ===")
                paths = get_run_paths(params, pair.name, run_idx, args.root)
                result = compute_model_steering(
                    concept_vectors=source_vectors(paths),
                    model_path=paths["src_model"],
                    mnist_loaders=mnist_loaders,
                    experiment=params.experiment,
                    layer_idx=params.src_layer_idx,
                    device=DEVICE,
                    restrict_to_experiment=True,
                )
                save_steering_npz(
                    result,
                    paths["src_model"].parent
                    / f"run_{run_idx}_{name}_model_steering_source.npz",
                )


if __name__ == "__main__":
    run_cli(main, SourceModelSteeringMlpParameters)
