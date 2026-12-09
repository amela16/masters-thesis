"""Pipeline stage 2: dump source/target MLP activations to .h5 files.
Next: ``mthesis.run.mlp.run_train_cavs_affinemaps_mlp``.
"""

from pathlib import Path

import torch
from loguru import logger
from torch import nn
from torch.utils.data import DataLoader

from mthesis.config import Split
from mthesis.experiments.concepts import MLP_CONCEPTS as EXPERIMENTS
from mthesis.models.vision_models.mlp import MLP
from mthesis.preprocess.load_images import get_mnist_loaders
from mthesis.run.common.activations import split_h5
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.parameters import MlpStageParameters
from mthesis.run.common.stage import Stage
from mthesis.utils.params_io import Params, load_params_from_json
from mthesis.utils.paths import get_run_paths


def write_mlp_activations(
    model_path: Path,
    out_path: Path,
    layer_idx: int,
    loaders: dict[Split, DataLoader],
) -> None:
    """Dump one MLP's post-ReLU activations at ``layer_idx``, with its inputs and labels.

    Iterate the loaders **unshuffled** so source/target rows stay aligned for
    affine-map fitting.
    """
    model = MLP.load_from_ckpt(model_path, device=str(DEVICE))
    model.eval()
    num_relus = sum(1 for m in model.modules() if isinstance(m, nn.ReLU))
    if not 1 <= layer_idx <= num_relus:
        raise ValueError(f"layer_idx {layer_idx} must be between 1 and {num_relus}.")

    with split_h5(out_path, tuple(loaders)) as writer, torch.no_grad():
        for split_name, loader in loaders.items():
            for images, labels in loader:
                acts = model(
                    x=images.to(DEVICE), layer_idx=layer_idx, return_activations=True
                )
                writer.append(
                    split_name,
                    {
                        "X": images.numpy(),
                        "y": labels.numpy(),
                        f"layer_{layer_idx}": acts.cpu().numpy(),
                    },
                )
    logger.info(f"Generated MLP activations: {out_path}")


def generate_run_activations(
    run_idx: int, params: Params, ckpts_root: Path, add_artifact: bool, arch: str
) -> dict[str, Path]:
    """Dump the training-digit activation .h5 file for both models of one run."""
    paths = get_run_paths(params, arch, run_idx, ckpts_root)

    roles = [
        ("source", "src_model", "src_h5", params.src_layer_idx),
        ("target", "tgt_model", "tgt_h5", params.tgt_layer_idx),
    ]
    for role, model_key, h5_key, layer_idx in roles:
        if not paths[model_key].exists():
            raise FileNotFoundError(
                f"Missing {role} model {paths[model_key]}; run "
                "mthesis.run.mlp.run_train_mlp first."
            )

        # Activations on the digits the models were trained on
        # (experiment.model_digits). The affine map uses every row; probes,
        # ROC and classifier steering filter to the pos/neg digits.
        train_loader, val_loader, test_loader = get_mnist_loaders(
            params=params,
            seed=params.A_data_seeds[run_idx],
            artifact=add_artifact,
            train_loader_shuffle=False,
        )
        write_mlp_activations(
            model_path=paths[model_key],
            out_path=paths[h5_key],
            layer_idx=layer_idx,
            loaders={"train": train_loader, "val": val_loader, "test": test_loader},
        )

    return paths


class GenerateActivationsMlpParameters(MlpStageParameters):
    add_artifact: bool = False


def main(params: GenerateActivationsMlpParameters) -> None:
    """MLP pipeline stage 2: store model activations to .h5."""
    logger.info(f"device: {DEVICE}")

    for name in params.experiment_names():
        experiment_params = load_params_from_json(
            params.params_path, device=DEVICE, experiment=EXPERIMENTS[name]
        )
        for run_idx in range(experiment_params.num_runs()):
            logger.info(
                f"=== [{name}] activations run {run_idx + 1}/{experiment_params.num_runs()} ==="
            )
            generate_run_activations(
                run_idx=run_idx,
                params=experiment_params,
                ckpts_root=params.ckpts_root,
                add_artifact=params.add_artifact,
                arch=params.arch_key(),
            )


class GenerateActivationsMlpStage(Stage[GenerateActivationsMlpParameters]):
    def output_dir(self) -> Path:
        return self.params.output_dir()

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(GenerateActivationsMlpStage)
