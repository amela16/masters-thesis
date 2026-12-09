"""Stitching accuracy and agreement with the target for already fitted runs.

Recomputes only the stitching table of the MLP and ResNet metrics stages from
the models and affine maps on disk:

* MLP: every ``<root>/<pair>/<concept>/<variant>/run_<i>`` with ``<variant>``
  in ``mlp_variants``, on the MNIST test digits the models were trained on.
  Stitches with A_ortho, A_ls and the extra maps of ``run_<i>_config.json``
  and writes ``run_<i>_stitching.csv`` into the run folder.
* ResNet: every ``<root>/<src>_<tgt>_<cut>_<cut>_<pool>`` folder, on the
  class-stratified ImageNet val sample. Stitches with A_ls, A_ortho and the
  extra maps of ``resnet_params`` and writes ``stitching.csv`` into the folder.

Both are also collected into ``<output_dir>/stitching_{mlp,resnet}.csv``.

Run from the repo root::

    python -m mthesis.run.run_stitching
    python -m mthesis.run.run_stitching resnet_roots=[]
"""

from pathlib import Path

import pandas as pd
from loguru import logger
from pydantic import BaseModel
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from mthesis.config import Experiment
from mthesis.experiments.concepts import MLP_CONCEPTS
from mthesis.models.vision_models.resnet import CUT_LAYER_BY_IDX, load_resnet
from mthesis.run.common.cli import CliParameters, run_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.config import extra_map_files, extra_maps_dir, load_extra_map_specs
from mthesis.run.mlp import run_metrics_mlp
from mthesis.run.resnet import run_metrics_resnet
from mthesis.utils.paths import get_git_root
from mthesis.utils.save import save_table

DEFAULT_OUTPUT_DIR = Path("ckpts/stitching")


class StitchingParameters(CliParameters):
    mlp_roots: list[Path] = [Path("ckpts/mlp_idx2"), Path("ckpts/mlp_idx3")]
    """MLP checkpoint roots holding <pair>/<concept>/<variant>/run_<i> folders."""
    mlp_variants: list[str] = ["vary_data_fix_models", "vary_data_fix_models_idx3"]
    """Run folders (<variant>) to include."""
    resnet_roots: list[Path] = [Path("ckpts/resnet/cleanneg1")]
    """ResNet probe-pool folders holding <src>_<tgt>_<cut>_<cut>_<pool> folders."""
    resnet_params: Path = Path("params/resnet/vary_data_fix_models.json")
    """Params JSON whose extra_maps block names the ResNet extra maps."""
    output_dir: Path = DEFAULT_OUTPUT_DIR
    """Folder for the collected stitching_{mlp,resnet}.csv tables."""


class MlpRunConfig(BaseModel):
    """The fields of run_<i>_config.json stitching needs."""

    run_idx: int
    src_layer_idx: int
    tgt_layer_idx: int
    experiment_name: str
    extra_maps: dict[str, dict[str, float | int | str]] = {}


class ResnetRunConfig(BaseModel):
    """The fields of extra_maps_config.json stitching needs."""

    source_model: str
    target_model: str
    cut_layer_src: int
    cut_layer_tgt: int


def mnist_test_loader(experiment: Experiment) -> DataLoader:
    """MNIST test images of the digits the models were trained on, as in get_mnist_loaders."""
    test = datasets.MNIST(
        root=get_git_root() / "data" / "images",
        train=False,
        download=True,
        transform=transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        ),
    )
    idx = [
        i for i, y in enumerate(test.targets.tolist()) if y in experiment.model_digits
    ]
    return DataLoader(Subset(test, idx), batch_size=128, shuffle=False)


def mlp_run_dirs(roots: list[Path], variants: list[str]) -> list[Path]:
    # _normalized pairs predate the model_digits change and the current maps.
    return sorted(
        cfg.parent
        for root in roots
        for cfg in root.glob("*/*/*/run_*/run_*_config.json")
        if cfg.parents[1].name in variants
        and not cfg.parents[3].name.endswith("_normalized")
    )


def resnet_run_dirs(roots: list[Path]) -> list[Path]:
    """Every ResNet run folder under the given pool folders."""
    return sorted(
        d for root in roots for d in root.iterdir() if (d / "A_ls.npz").exists()
    )


def mlp_config(run_dir: Path) -> MlpRunConfig:
    """Load the config of one MLP run."""
    return MlpRunConfig.model_validate_json(
        next(run_dir.glob("run_*_config.json")).read_text()
    )


def mlp_map_paths(run_dir: Path, cfg: MlpRunConfig) -> dict[str, Path]:
    """Return {A_<name>: path} of the maps of one MLP run."""
    stem, s, t = f"run_{cfg.run_idx}", cfg.src_layer_idx, cfg.tgt_layer_idx
    return {
        f"A_{name}": run_dir / f"{stem}_A_{name}_idx{s}_to_idx{t}.npz"
        for name in ["ortho", "ls", *cfg.extra_maps]
    }


def mlp_stitching(run_dir: Path) -> pd.DataFrame:
    cfg = mlp_config(run_dir)
    stem, s, t = f"run_{cfg.run_idx}", cfg.src_layer_idx, cfg.tgt_layer_idx
    maps = mlp_map_paths(run_dir, cfg)
    models = [run_dir / f"{stem}_source.pth", run_dir / f"{stem}_target.pth"]
    if missing := [str(p) for p in [*models, *maps.values()] if not p.exists()]:
        raise FileNotFoundError("Missing:\n  " + "\n  ".join(missing))
    df = run_metrics_mlp.compute_stitching(
        src_model=models[0],
        tgt_model=models[1],
        map_paths=maps,
        src_layer_idx=s,
        tgt_layer_idx=t,
        test_loader=mnist_test_loader(MLP_CONCEPTS[cfg.experiment_name]),
        device=DEVICE,
    )
    df.to_csv(run_dir / f"{stem}_stitching.csv", index=False)
    return df.assign(
        root=run_dir.parents[3].name,
        pair=run_dir.parents[2].name,
        concept=cfg.experiment_name,
        variant=run_dir.parents[0].name,
        run=cfg.run_idx,
        layer=s,
    )


def resnet_config(run_dir: Path, params_path: Path) -> ResnetRunConfig:
    """Load the config of one ResNet run, which must have equal cut layers."""
    specs = load_extra_map_specs(params_path)
    config_path = extra_maps_dir(run_dir, specs) / "extra_maps_config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"{config_path} missing: the extra maps of {params_path} were not fitted here"
        )
    cfg = ResnetRunConfig.model_validate_json(config_path.read_text())
    if cfg.cut_layer_src != cfg.cut_layer_tgt:
        raise ValueError(f"{run_dir}: stitching needs equal source/target cut layers")
    return cfg


def resnet_map_paths(run_dir: Path, params_path: Path) -> dict[str, Path]:
    """Return {name: path} of the maps of one ResNet run."""
    specs = load_extra_map_specs(params_path)
    extra = extra_map_files(run_dir, specs)
    maps = {
        "ls": run_dir / "A_ls.npz",
        "ortho": run_dir / "A_ortho.npz",
    } | {name: extra[f"A_{name}"] for name in specs}
    # Without a configured identity map the metrics stage writes its own baseline.
    if "identity" not in specs and (run_dir / "A_identity.npz").exists():
        maps["identity"] = run_dir / "A_identity.npz"
    return maps


def resnet_stitching(run_dir: Path, params_path: Path) -> pd.DataFrame:
    cfg = resnet_config(run_dir, params_path)
    maps = resnet_map_paths(run_dir, params_path)
    if missing := [str(p) for p in maps.values() if not p.exists()]:
        raise FileNotFoundError("Missing:\n  " + "\n  ".join(missing))

    src_model, src_transform = load_resnet(cfg.source_model, DEVICE)
    tgt_model, tgt_transform = load_resnet(cfg.target_model, DEVICE)
    df = run_metrics_resnet.compute_stitching(
        src_model,
        src_transform,
        tgt_model,
        tgt_transform,
        maps,
        CUT_LAYER_BY_IDX[cfg.cut_layer_src],
        DEVICE,
        save_path=run_dir / "stitching.csv",
    )
    return df.assign(
        pool=run_dir.parent.name,
        source=cfg.source_model,
        target=cfg.target_model,
        layer=cfg.cut_layer_src,
    )


def main(args: StitchingParameters) -> None:
    mlp_dirs = mlp_run_dirs(args.mlp_roots, args.mlp_variants)
    resnet_dirs = resnet_run_dirs(args.resnet_roots)
    if not mlp_dirs and not resnet_dirs:
        raise SystemExit("No MLP runs or ResNet folders found under the given roots")
    logger.info(
        f"device: {DEVICE}; {len(mlp_dirs)} MLP runs, {len(resnet_dirs)} ResNet folders"
    )

    # Collected tables are rewritten after every run, so a job that dies late keeps the rest.
    mlp_frames: list[pd.DataFrame] = []
    for run_dir in mlp_dirs:
        logger.info(f"[mlp] {run_dir}")
        mlp_frames.append(mlp_stitching(run_dir))
        save_table(
            pd.concat(mlp_frames),
            args.output_dir / "stitching_mlp.csv",
            "MLP stitching",
        )

    resnet_frames: list[pd.DataFrame] = []
    for run_dir in resnet_dirs:
        logger.info(f"[resnet] {run_dir}")
        resnet_frames.append(resnet_stitching(run_dir, args.resnet_params))
        save_table(
            pd.concat(resnet_frames),
            args.output_dir / "stitching_resnet.csv",
            "ResNet stitching",
        )


if __name__ == "__main__":
    run_cli(main, StitchingParameters)
