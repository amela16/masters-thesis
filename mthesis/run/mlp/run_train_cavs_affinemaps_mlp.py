"""Pipeline stage 3: fit the CAV probes and the affine maps.

For every run:

* CAV probes (logistic + diff-of-means) are fit **per model, on the
  experiment's pos/neg digits only** (``run_<i>_{source,target}_idx<L>.h5``).
* The affine map A (least-squares, orthogonal/Procrustes, plus any configured
  extra maps) is fit **on the digits the models were trained on** (the same
  ``run_<i>_{source,target}_idx<L>.h5`` files), so the stitched model sees the
  same logits as its endpoints. ``normalize_a`` fits every map on
  L2-row-normalized activations instead of raw ones.

Next: ``mthesis.run.mlp.run_metrics_mlp``.
"""

from pathlib import Path

from loguru import logger
from torch.utils.data import DataLoader

from mthesis.config import Split
from mthesis.experiments.concepts import MLP_CONCEPTS as EXPERIMENTS
from mthesis.metrics.pearson_transfer_table import append_pearson_rows
from mthesis.preprocess.load_activations import (
    affine_loader,
    generate_binary_activations,
)
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.fit import fit_and_save_affine_maps, fit_and_save_probes
from mthesis.run.common.parameters import MlpStageParameters
from mthesis.run.common.stage import Stage
from mthesis.utils.params_io import Params, load_params_from_json
from mthesis.utils.paths import get_run_paths


def fit_run(
    run_idx: int,
    params: Params,
    ckpts_root: Path,
    arch: str,
    src_arch: str,
    tgt_arch: str,
    normalized: bool = False,
) -> dict[str, Path]:
    if not (
        params.A_data_seeds == params.src_clf_data_seeds == params.tgt_clf_data_seeds
    ):
        raise ValueError(
            "A_data_seeds, src_clf_data_seeds and tgt_clf_data_seeds must match "
            f"(got {params.A_data_seeds}, {params.src_clf_data_seeds}, "
            f"{params.tgt_clf_data_seeds})."
        )

    paths = get_run_paths(params, arch, run_idx, ckpts_root)

    if params.centered:
        raise NotImplementedError(
            "centered=True map fitting is not wired up yet; the current MLP "
            "configs use centered=False."
        )

    for h5_key, layer_idx, clf_key, vmean_key in (
        ("src_h5", params.src_layer_idx, "src_clf", "src_vmean"),
        ("tgt_h5", params.tgt_layer_idx, "tgt_clf", "tgt_vmean"),
    ):
        if not paths[h5_key].exists():
            raise FileNotFoundError(
                f"Missing activation file {paths[h5_key]}; run "
                "mthesis.run.mlp.run_generate_activation_files_mlp first."
            )
        X_train, y_train, mu = generate_binary_activations(
            pos_class=params.experiment.pos,
            neg_class=params.experiment.neg,
            h5_path=paths[h5_key],
            split="train",
            layer_idx=layer_idx,
            centered=params.centered,
        )
        fit_and_save_probes(
            X_train, y_train, paths[clf_key], paths[vmean_key], center=mu
        )

    def loader(split: Split) -> DataLoader:
        return affine_loader(
            paths["src_h5"],
            paths["tgt_h5"],
            params.device,
            src_idx=params.src_layer_idx,
            tgt_idx=params.tgt_layer_idx,
            split=split,
        )

    rows = fit_and_save_affine_maps(
        train_loader=loader("train"),
        eval_loader=loader("test"),
        map_paths=paths,
        extra_map_specs=params.extra_maps,
        device=params.device,
        normalized=normalized,
        experiment=params.experiment.name,
        source_model=src_arch,
        target_model=tgt_arch,
        eval_split="test",
        run=run_idx,
    )
    append_pearson_rows(rows)
    return paths


class TrainCavsAffineMapsMlpParameters(MlpStageParameters):
    pass


def main(params: TrainCavsAffineMapsMlpParameters) -> None:
    """MLP pipeline stage 3: fit CAV probes + affine maps."""
    logger.info(f"device: {DEVICE}")

    for name in params.experiment_names():
        experiment_params = load_params_from_json(
            params.params_path, device=DEVICE, experiment=EXPERIMENTS[name]
        )
        for run_idx in range(experiment_params.num_runs()):
            logger.info(
                f"=== [{name}] cavs+affinemaps run {run_idx + 1}/{experiment_params.num_runs()} ==="
            )
            fit_run(
                run_idx=run_idx,
                params=experiment_params,
                ckpts_root=params.ckpts_root,
                arch=params.arch_key(),
                src_arch=params.src_arch,
                tgt_arch=params.tgt_arch,
                normalized=params.normalize_a,
            )


class TrainCavsAffineMapsMlpStage(Stage[TrainCavsAffineMapsMlpParameters]):
    def output_dir(self) -> Path:
        return self.params.output_dir()

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(TrainCavsAffineMapsMlpStage)
