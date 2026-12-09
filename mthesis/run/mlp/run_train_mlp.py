"""Pipeline Step: 1
Train the source and target MLPs
"""

import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from loguru import logger

from mthesis.experiments.concepts import MLP_CONCEPTS as EXPERIMENTS
from mthesis.models.vision_models.mlp import train_mlp
from mthesis.preprocess.load_images import get_mnist_loaders
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.parameters import MlpStageParameters
from mthesis.run.common.stage import Stage
from mthesis.utils.params_io import Params, load_params_from_json, save_run_config
from mthesis.utils.paths import get_git_root, get_run_dir, get_run_paths

VISION_MODEL_DIR = get_git_root() / "params" / "mlp" / "vision_model"


def load_mlp_arch(name: str) -> dict:
    """Read one ``params/mlp/vision_model/<name>.yaml`` architecture config."""
    path = VISION_MODEL_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Unknown MLP architecture {name!r}: {path} not found")
    with path.open() as f:
        cfg = yaml.safe_load(f)["model"]
    return cfg


def _set_seed(seed: int) -> None:
    random.seed(seed)
    # Seeds libraries that draw from numpy's global RNG.
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def copy_run_models(
    models_from: str,
    params: Params,
    pair: str,
    run_idx: int,
    paths: dict[str, Path],
    hidden_dims: dict[str, tuple[int, int, int]],
) -> None:
    """Copy one run's source and target models from ``models_from`` instead of training them."""
    from_dir = (
        Path(models_from.format(experiment=params.experiment.name, pair=pair))
        / f"run_{run_idx}"
    )
    # Layer indices may differ: the models do not depend on them.
    from_cfg = json.loads((from_dir / f"run_{run_idx}_config.json").read_text())
    expected = {
        "src_model_seed": params.src_model_seeds[run_idx],
        "tgt_model_seed": params.tgt_model_seeds[run_idx],
        "src_model_data_seed": params.src_model_data_seeds[run_idx],
        "tgt_model_data_seed": params.tgt_model_data_seeds[run_idx],
    }
    mismatched = {
        k: from_cfg.get(k) for k, v in expected.items() if from_cfg.get(k) != v
    }
    if mismatched:
        raise ValueError(f"{from_dir} was trained with other seeds: {mismatched}")

    for model_key, dims in hidden_dims.items():
        from_path = from_dir / paths[model_key].name
        state = torch.load(from_path, map_location="cpu", weights_only=True)
        found = tuple(state[f"layer{i}.weight"].shape[0] for i in (1, 2, 3))
        if found != dims:
            raise ValueError(f"{from_path} has hidden_dims {found}, expected {dims}")
        shutil.copy2(from_path, paths[model_key])
        logger.info(f"Copied {from_path} to {paths[model_key]}")


def train_run(
    run_idx: int,
    params: Params,
    src_hidden_dims: tuple[int, int, int],
    tgt_hidden_dims: tuple[int, int, int],
    ckpts_root: Path,
    add_artifact: bool,
    arch: str,
) -> dict[str, Path]:
    """Train (or copy, see ``Params.models_from``) both MLPs of one run; returns the run's canonical artifact paths."""
    if not (
        params.A_data_seeds == params.src_clf_data_seeds == params.tgt_clf_data_seeds
    ):
        raise ValueError(
            "A_data_seeds, src_clf_data_seeds and tgt_clf_data_seeds must match "
            f"(got {params.A_data_seeds}, {params.src_clf_data_seeds}, "
            f"{params.tgt_clf_data_seeds})."
        )

    run_dir = get_run_dir(params, arch, run_idx, ckpts_root)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_run_config(
        params=params,
        run_idx=run_idx,
        folder_dir=run_dir,
        filename=f"run_{run_idx}_config.json",
    )
    paths = get_run_paths(params, arch, run_idx, ckpts_root)
    if params.models_from:
        copy_run_models(
            params.models_from,
            params,
            Path(arch).name,
            run_idx,
            paths,
            {"src_model": src_hidden_dims, "tgt_model": tgt_hidden_dims},
        )
        return paths

    roles = [
        (
            "source",
            "src_model",
            params.src_model_data_seeds,
            params.src_model_seeds,
            src_hidden_dims,
        ),
        (
            "target",
            "tgt_model",
            params.tgt_model_data_seeds,
            params.tgt_model_seeds,
            tgt_hidden_dims,
        ),
    ]
    for role, model_key, data_seeds, model_seeds, hidden_dims in roles:
        _set_seed(data_seeds[run_idx])
        train_loader, val_loader, _ = get_mnist_loaders(
            params=params,
            seed=data_seeds[run_idx],
            artifact=add_artifact,
            train_loader_shuffle=True,
        )
        _set_seed(model_seeds[run_idx])
        train_mlp(
            train_loader=train_loader,
            val_loader=val_loader,
            device=params.device,
            model_name=f"run_{run_idx}_{role}",
            save_path=paths[model_key],
            hidden_dims=hidden_dims,
        )

    return paths


class TrainMlpParameters(MlpStageParameters):
    add_artifact: bool = False
    """Stamp the CleverHans square on positive-class images."""


def main(params: TrainMlpParameters) -> None:
    """MLP pipeline stage 1: train models."""
    logger.info(f"device: {DEVICE}")

    src_cfg = load_mlp_arch(params.src_arch)
    tgt_cfg = load_mlp_arch(params.tgt_arch)
    src_hidden_dims = tuple(src_cfg["hidden_dims"])
    tgt_hidden_dims = tuple(tgt_cfg["hidden_dims"])
    logger.info(f"source arch {params.src_arch}: hidden_dims={src_hidden_dims}")
    logger.info(f"target arch {params.tgt_arch}: hidden_dims={tgt_hidden_dims}")

    for name in params.experiment_names():
        experiment_params = load_params_from_json(
            params.params_path, device=DEVICE, experiment=EXPERIMENTS[name]
        )
        for run_idx in range(experiment_params.num_runs()):
            logger.info(
                f"=== [{name}] train run {run_idx + 1}/{experiment_params.num_runs()} ==="
            )
            train_run(
                run_idx=run_idx,
                params=experiment_params,
                src_hidden_dims=src_hidden_dims,  # type: ignore[arg-type]
                tgt_hidden_dims=tgt_hidden_dims,  # type: ignore[arg-type]
                ckpts_root=params.ckpts_root,
                add_artifact=params.add_artifact,
                arch=params.arch_key(),
            )


class TrainMlpStage(Stage[TrainMlpParameters]):
    def output_dir(self) -> Path:
        return self.params.output_dir()

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(TrainMlpStage)
