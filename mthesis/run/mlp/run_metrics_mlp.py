"""Pipeline stage 4: compute the transfer metrics.

For every run,
computes and saves:

* ROC-AUC -- source/target probes and every transferred concept vector,
  evaluated on the experiment's pos/neg digits only.
* Cosine similarity + dot product -- concept-vector agreement tables (probe
  vs. transferred probe, transferred vs. target activations), pos/neg digits.
* Representation alignment -- cosine sim, linear CKA, mean/covariance shift
  between raw source/target activations, before and after each affine map
  (pos/neg digits, one row per map/split).
* A diagnostics -- conditioning (rank, condition number, orthogonality
  residual) and per-split fit residuals for every affine map of the run.
* Classifier steering -- probe-space steering sweep on the target probe,
  pos/neg digits only.
* Model steering -- full-model steering sweep through the target MLP, on the
  digits the models were trained on (experiment.model_digits).
* Model accuracy -- source, target and every stitched model (one per affine
  map), evaluated on the digits the models were trained on.
* Stitching -- test-split top-1 accuracy of target, source and every stitched
  model, plus their agreement with the target, from one set of predictions.

Next: ``mthesis.run.mlp.run_explainmethods_mlp``.
"""

from pathlib import Path

import pandas as pd
import torch
from loguru import logger
from torch.utils.data import DataLoader

from mthesis.experiments.concepts import MLP_CONCEPTS as EXPERIMENTS
from mthesis.metrics.a_diagnostics import diagnose_A
from mthesis.metrics.probe_comparison.acc_table import (
    calculate_model_accuracies,
    stitching_table,
)
from mthesis.metrics.probe_comparison.cosine_sim_table import compute_cosine_sim_table
from mthesis.metrics.probe_comparison.dot_prod_table import compute_dot_prod
from mthesis.metrics.probe_comparison.roc_auc_table import compute_roc_table
from mthesis.metrics.representation_alignment import (
    compute_representation_alignment_table,
)
from mthesis.metrics.steering.model_steering import (
    compute_model_steering,
    save_steering_npz,
)
from mthesis.metrics.steering.probe_steering import compute_probe_steering
from mthesis.models.vision_models.mlp import MLP
from mthesis.models.vision_models.stitched_mlp import StitchedMLP
from mthesis.preprocess.load_activations import get_activations_binary_loaders
from mthesis.preprocess.load_images import get_mnist_loaders
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.parameters import MlpStageParameters
from mthesis.run.common.stage import Stage
from mthesis.transfer.concept_vectors import build_concept_vectors
from mthesis.utils.params_io import Params, load_params_from_json
from mthesis.utils.paths import extra_map_paths, get_run_paths


# ---------------------------------------------------------------------------
# Binary (pos/neg) activation loaders, shared by ROC/cosine-sim/dot-prod
# ---------------------------------------------------------------------------
def _binary_loaders(params: Params, paths: dict[str, Path]) -> tuple[dict, dict]:
    src_loaders = get_activations_binary_loaders(
        pos_class=params.experiment.pos,
        neg_class=params.experiment.neg,
        h5_path=paths["src_h5"],
        layer_idx=params.src_layer_idx,
        center=False,
        device=params.device,
    )
    tgt_loaders = get_activations_binary_loaders(
        pos_class=params.experiment.pos,
        neg_class=params.experiment.neg,
        h5_path=paths["tgt_h5"],
        layer_idx=params.tgt_layer_idx,
        center=False,
        device=params.device,
    )
    return src_loaders, tgt_loaders


# ---------------------------------------------------------------------------
# ROC-AUC (pos/neg digits only)
# ---------------------------------------------------------------------------
def _roc_auc(
    run_idx: int,
    params: Params,
    paths: dict[str, Path],
    concept_vectors: dict,
    src_loaders: dict,
    tgt_loaders: dict,
    run_dir: Path,
) -> pd.DataFrame:
    extras = extra_map_paths(paths)
    stem = f"run_{run_idx}_{params.experiment.name}"
    return compute_roc_table(
        concept_vectors=concept_vectors,
        src_acts_loaders=src_loaders,
        tgt_acts_loaders=tgt_loaders,
        A_ortho_path=paths["A_ortho"],
        A_ls_path=paths["A_ls"],
        device=params.device,
        save_path=run_dir / f"{stem}_rocauc.csv",
        extra_map_paths=extras or None,
    )


# ---------------------------------------------------------------------------
# Cosine similarity + dot product (pos/neg digits only)
# ---------------------------------------------------------------------------
def _cosine_sim(
    run_idx: int,
    params: Params,
    paths: dict[str, Path],
    concept_vectors: dict,
    src_loaders: dict,
    tgt_loaders: dict,
    run_dir: Path,
) -> pd.DataFrame:
    extras = extra_map_paths(paths)
    stem = f"run_{run_idx}_{params.experiment.name}"
    return compute_cosine_sim_table(
        concept_vectors=concept_vectors,
        src_acts_loaders=src_loaders,
        tgt_acts_loaders=tgt_loaders,
        A_ortho_path=paths["A_ortho"],
        A_ls_path=paths["A_ls"],
        save_path=run_dir / f"{stem}_cosim.csv",
        device=params.device,
        extra_map_paths=extras or None,
    )


def _representation_alignment(
    run_idx: int,
    params: Params,
    paths: dict[str, Path],
    src_loaders: dict,
    tgt_loaders: dict,
    run_dir: Path,
    arch: str,
) -> pd.DataFrame:
    extras = extra_map_paths(paths)
    stem = f"run_{run_idx}_{params.experiment.name}"
    return compute_representation_alignment_table(
        architecture_type=arch,
        src_acts_loaders=src_loaders,
        tgt_acts_loaders=tgt_loaders,
        A_ortho_path=paths["A_ortho"],
        A_ls_path=paths["A_ls"],
        save_path=run_dir / f"{stem}_repr_alignment.csv",
        device=params.device,
        extra_map_paths=extras or None,
    )


def _dot_prod(
    run_idx: int,
    params: Params,
    paths: dict[str, Path],
    concept_vectors: dict,
    run_dir: Path,
) -> pd.DataFrame:
    extras = extra_map_paths(paths)
    stem = f"run_{run_idx}_{params.experiment.name}"
    return compute_dot_prod(
        concept_vectors=concept_vectors,
        save_path=run_dir / f"{stem}_dotprod.csv",
        device=params.device,
        extra_map_names=list(extras.keys()) or None,
    )


# ---------------------------------------------------------------------------
# A diagnostics: conditioning/residuals for every affine map of the run
# ---------------------------------------------------------------------------
def _a_diagnostics(
    run_idx: int,
    params: Params,
    paths: dict[str, Path],
    run_dir: Path,
) -> pd.DataFrame:
    map_keys = ["A_ls", "A_ortho"] + [f"A_{n}" for n in extra_map_paths(paths)]
    rows: list[dict] = []
    for key in map_keys:
        A_path = paths[key]
        df = diagnose_A(
            A_path=A_path,
            src_h5_path=paths["src_h5"],
            tgt_h5_path=paths["tgt_h5"],
            src_layer_idx=params.src_layer_idx,
            tgt_layer_idx=params.tgt_layer_idx,
            save_path=A_path.with_name(A_path.stem + "_diagnostics.csv"),
            src_clf_path=paths["src_clf"],
            device=params.device,
        )
        row = df.iloc[0].to_dict()
        row.update(
            {
                "run_prefix": f"run_{run_idx}",
                "map_type": key.removeprefix("A_"),
                "centered": params.centered,
            }
        )
        rows.append(row)
    df_all = pd.DataFrame(rows)
    stem = f"run_{run_idx}_{params.experiment.name}"
    df_all.to_csv(run_dir / f"{stem}_a_diagnostics.csv", index=False)
    return df_all


# ---------------------------------------------------------------------------
# Classifier steering (pos/neg digits only)
# ---------------------------------------------------------------------------
def _classifier_steering(
    run_idx: int,
    params: Params,
    paths: dict[str, Path],
    concept_vectors: dict,
    tgt_loaders: dict,
    run_dir: Path,
) -> dict:
    result = compute_probe_steering(
        concept_vectors=concept_vectors,
        tgt_acts_loaders_binarylabels=tgt_loaders,
        tgt_clf_path=paths["tgt_clf"],
        device=params.device,
    )
    stem = f"run_{run_idx}_{params.experiment.name}"
    save_steering_npz(result, run_dir / f"{stem}_clf_steering.npz")
    return result


# ---------------------------------------------------------------------------
# Model steering (model digits)
# ---------------------------------------------------------------------------
def _model_steering(
    run_idx: int,
    params: Params,
    paths: dict[str, Path],
    concept_vectors: dict,
    add_artifact: bool,
    run_dir: Path,
) -> dict:
    mnist_loaders = get_mnist_loaders(
        params=params,
        seed=params.tgt_model_data_seeds[run_idx],
        artifact=add_artifact,
        train_loader_shuffle=False,
    )
    result = compute_model_steering(
        concept_vectors=concept_vectors,
        model_path=paths["tgt_model"],
        mnist_loaders=mnist_loaders,
        experiment=params.experiment,
        layer_idx=params.tgt_layer_idx,
        device=params.device,
        restrict_to_experiment=True,
    )
    stem = f"run_{run_idx}_{params.experiment.name}"
    save_steering_npz(result, run_dir / f"{stem}_model_steering.npz")
    return result


# ---------------------------------------------------------------------------
# Model accuracy (training digits): source, target, every stitched map
# ---------------------------------------------------------------------------
def _model_accuracies(
    run_idx: int,
    params: Params,
    paths: dict[str, Path],
    add_artifact: bool,
    run_dir: Path,
) -> pd.DataFrame:
    device = params.device
    src_loaders = get_mnist_loaders(
        params=params,
        seed=params.src_model_data_seeds[run_idx],
        artifact=add_artifact,
        train_loader_shuffle=True,
    )
    tgt_loaders = get_mnist_loaders(
        params=params,
        seed=params.tgt_model_data_seeds[run_idx],
        artifact=add_artifact,
        train_loader_shuffle=True,
    )
    act_loaders = get_mnist_loaders(
        params=params,
        seed=params.A_data_seeds[run_idx],
        artifact=add_artifact,
        train_loader_shuffle=False,
    )

    rows: list = []
    rows += calculate_model_accuracies(
        model_path=paths["tgt_model"],
        data_loaders=tgt_loaders,
        model_name="Target",
        save_path=run_dir / f"run_{run_idx}_acc_target_model.csv",
        device=device,
    )
    rows += calculate_model_accuracies(
        model_path=paths["src_model"],
        data_loaders=src_loaders,
        model_name="Source",
        save_path=run_dir / f"run_{run_idx}_acc_source_model.csv",
        device=device,
    )

    for map_type in _stitched_map_types(paths):
        stitched = StitchedMLP(
            src_model_ckpt=paths["src_model"],
            tgt_model_ckpt=paths["tgt_model"],
            A_ckpt=paths[map_type],
            src_layer_idx=params.src_layer_idx,
            tgt_layer_idx=params.tgt_layer_idx,
            device=device,
        )
        stitched_path = paths[f"stitched_model_{map_type}"]
        torch.save(
            {
                "state_dict": stitched.state_dict(),
                "init_args": {
                    "src_model_ckpt": str(paths["src_model"]),
                    "tgt_model_ckpt": str(paths["tgt_model"]),
                    "A_ckpt": str(paths[map_type]),
                    "src_layer_idx": params.src_layer_idx,
                    "tgt_layer_idx": params.tgt_layer_idx,
                },
            },
            stitched_path,
        )
        rows += calculate_model_accuracies(
            model_path=stitched_path,
            data_loaders=act_loaders,
            model_name=f"Stitched - {map_type}",
            save_path=run_dir / f"run_{run_idx}_acc_stitched_model_{map_type}.csv",
            device=device,
            stitched_mlp=True,
        )

    df = pd.DataFrame(rows, columns=["model", "split", "acc"])
    df.to_csv(run_dir / f"run_{run_idx}_acc_all_models.csv", index=False)
    return df


def _stitched_map_types(paths: dict[str, Path]) -> list[str]:
    return ["A_ortho", "A_ls"] + [f"A_{n}" for n in extra_map_paths(paths)]


def _predictions(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> torch.Tensor:
    with torch.no_grad():
        return torch.cat([model(x.to(device)).argmax(1).cpu() for x, _ in loader])


def compute_stitching(
    src_model: Path,
    tgt_model: Path,
    map_paths: dict[str, Path],
    src_layer_idx: int,
    tgt_layer_idx: int,
    test_loader: DataLoader,
    device: torch.device,
) -> pd.DataFrame:
    """Top-1 accuracy and agreement with the target of target, source and one stitched model per map."""
    models: dict[str, MLP | StitchedMLP] = {
        "Target": MLP.load_from_ckpt(tgt_model, device),
        "Source": MLP.load_from_ckpt(src_model, device),
    } | {
        f"Stitched - {name}": StitchedMLP(
            src_model, tgt_model, path, src_layer_idx, tgt_layer_idx, device
        )
        for name, path in map_paths.items()
    }
    preds = {
        name: _predictions(model, test_loader, device) for name, model in models.items()
    }
    labels = torch.cat([y for _, y in test_loader])
    return stitching_table(preds, labels)


def _stitching(
    run_idx: int,
    params: Params,
    paths: dict[str, Path],
    add_artifact: bool,
    run_dir: Path,
) -> pd.DataFrame:
    """Top-1 accuracy and agreement with the target of every model on the test split."""
    # The seed only splits train/val, so every model sees the same test images.
    test_loader = get_mnist_loaders(
        params=params, seed=params.tgt_model_data_seeds[run_idx], artifact=add_artifact
    )[2]
    df = compute_stitching(
        src_model=paths["src_model"],
        tgt_model=paths["tgt_model"],
        map_paths={m: paths[m] for m in _stitched_map_types(paths)},
        src_layer_idx=params.src_layer_idx,
        tgt_layer_idx=params.tgt_layer_idx,
        test_loader=test_loader,
        device=params.device,
    )
    df.to_csv(run_dir / f"run_{run_idx}_stitching.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def compute_run_metrics(
    run_idx: int, params: Params, ckpts_root: Path, add_artifact: bool, arch: str
) -> dict:
    paths = get_run_paths(params, arch, run_idx, ckpts_root)
    run_dir = paths["src_model"].parent
    extras = extra_map_paths(paths)

    required = [
        "src_h5",
        "tgt_h5",
        "src_clf",
        "tgt_clf",
        "src_vmean",
        "tgt_vmean",
        "A_ortho",
        "A_ls",
    ] + [f"A_{n}" for n in extras]
    missing = [str(paths[k]) for k in required if not paths[k].exists()]
    if missing:
        raise FileNotFoundError(
            "Missing artifact(s); run the earlier pipeline stages first:\n  "
            + "\n  ".join(missing)
        )

    concept_vectors = build_concept_vectors(
        src_clf_path=paths["src_clf"],
        tgt_clf_path=paths["tgt_clf"],
        A_ortho_path=paths["A_ortho"],
        A_ls_path=paths["A_ls"],
        device=params.device,
        src_vmean_path=paths["src_vmean"],
        tgt_vmean_path=paths["tgt_vmean"],
        extra_map_paths=extras or None,
    )

    src_loaders, tgt_loaders = _binary_loaders(params, paths)

    df_roc = _roc_auc(
        run_idx, params, paths, concept_vectors, src_loaders, tgt_loaders, run_dir
    )
    df_sim = _cosine_sim(
        run_idx, params, paths, concept_vectors, src_loaders, tgt_loaders, run_dir
    )
    df_dot = _dot_prod(run_idx, params, paths, concept_vectors, run_dir)
    df_repr_align = _representation_alignment(
        run_idx, params, paths, src_loaders, tgt_loaders, run_dir, arch
    )
    df_a_diag = _a_diagnostics(run_idx, params, paths, run_dir)
    clf_steer = _classifier_steering(
        run_idx, params, paths, concept_vectors, tgt_loaders, run_dir
    )
    model_steer = _model_steering(
        run_idx, params, paths, concept_vectors, add_artifact, run_dir
    )
    df_acc = _model_accuracies(run_idx, params, paths, add_artifact, run_dir)
    df_stitching = _stitching(run_idx, params, paths, add_artifact, run_dir)

    return {
        "df_roc": df_roc,
        "df_sim": df_sim,
        "df_dot": df_dot,
        "df_repr_align": df_repr_align,
        "df_a_diag": df_a_diag,
        "df_acc": df_acc,
        "df_stitching": df_stitching,
        "clf_steer": clf_steer,
        "model_steer": model_steer,
    }


class MetricsMlpParameters(MlpStageParameters):
    add_artifact: bool = False


def main(params: MetricsMlpParameters) -> None:
    """MLP pipeline stage 4: compute metrics."""
    logger.info(f"device: {DEVICE}")

    for name in params.experiment_names():
        experiment_params = load_params_from_json(
            params.params_path, device=DEVICE, experiment=EXPERIMENTS[name]
        )
        for run_idx in range(experiment_params.num_runs()):
            logger.info(
                f"=== [{name}] metrics run {run_idx + 1}/{experiment_params.num_runs()} ==="
            )
            compute_run_metrics(
                run_idx=run_idx,
                params=experiment_params,
                ckpts_root=params.ckpts_root,
                add_artifact=params.add_artifact,
                arch=params.arch_key(),
            )


class MetricsMlpStage(Stage[MetricsMlpParameters]):
    def output_dir(self) -> Path:
        return self.params.output_dir()

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(MetricsMlpStage)
