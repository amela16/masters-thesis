"""Model-alignment evaluation of the fitted affine maps.

Scores every requested map of the MLP and ResNet runs on reconstruction error
and cosine similarity (test activations) and on the accuracy and agreement with
the target of the stitched model. Writes one CSV per metric and dataset into
``output_dir``. Finished runs stay in ``output_dir/parts`` until every CSV is
written, so resubmitting a job that hit its time limit resumes it.

Run from the repo root::

    python -m mthesis.run.run_model_alignment
"""

import shutil
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pandas as pd
from loguru import logger

from mthesis.metrics.a_diagnostics import load_split, residual_metrics
from mthesis.run.common.cli import run_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.resnet.run_generate_activation_files_resnet import a_activations
from mthesis.run.run_stitching import (
    MlpRunConfig,
    StitchingParameters,
    mlp_config,
    mlp_map_paths,
    mlp_run_dirs,
    mlp_stitching,
    resnet_config,
    resnet_map_paths,
    resnet_run_dirs,
    resnet_stitching,
)
from mthesis.utils.loaders import load_affine_mapping
from mthesis.utils.save import save_table

ENDPOINTS = ["Source", "Target"]
METRICS = ["rmse", "cosine", "accuracy", "agreement"]
# (metric, dataset, file name)
OUTPUTS = [
    ("rmse", "zero_vs_one", "reconstruction_error_mlp_zerovsone.csv"),
    ("rmse", "loop_vs_noloop", "reconstruction_error_mlp_loopvsnoloop.csv"),
    ("rmse", "watermark", "reconstruction_error_resnet_watermark.csv"),
    ("cosine", "zero_vs_one", "cosine_act_mlp_zerovsone.csv"),
    ("cosine", "loop_vs_noloop", "cosine_act_error_mlp_loopvsnoloop.csv"),
    ("cosine", "watermark", "cosine_act_error_resnet_watermark.csv"),
    ("accuracy", "zero_vs_one", "stitched_accuracy_mlp_zerovsone.csv"),
    ("accuracy", "loop_vs_noloop", "stitched_accuracy_mlp_loopvsnoloop.csv"),
    ("accuracy", "watermark", "stitched_accuracy_resnet_watermark.csv"),
    ("agreement", "zero_vs_one", "stitched_agreement_mlp_zerovsone.csv"),
    ("agreement", "loop_vs_noloop", "stitched_agreement_mlp_loopvsnoloop.csv"),
    ("agreement", "watermark", "stitched_agreement_resnet_watermark.csv"),
]


class ModelAlignmentParameters(StitchingParameters):
    maps: list[str] = [
        "ortho",
        "ls",
        "cond1",
        "cond5",
        "cond10",
        "cond30",
        "random",
        "identity",
    ]
    """Affine maps to evaluate; every run must have all of them."""
    output_dir: Path = Path("ckpts/evaluation")
    """Folder for the CSV tables, created if missing."""


def alignment(
    src_h5: Path,
    src_layer: int,
    tgt_h5: Path,
    tgt_layer: int,
    map_paths: dict[str, Path],
    maps: list[str],
) -> pd.DataFrame:
    """Return the test-split RMSE and cosine similarity of every requested map."""
    named = {name.removeprefix("A_"): path for name, path in map_paths.items()}
    if missing := [name for name in maps if name not in named]:
        raise ValueError(f"Maps not fitted for {src_h5}: {missing}")
    X = load_split(src_h5, src_layer, "test", DEVICE)
    Y = load_split(tgt_h5, tgt_layer, "test", DEVICE)
    rows = []
    for name in maps:
        # Not diagnose_A: on GPU its eigvals call overwrites an orthogonal A in place.
        A, b, _, _ = load_affine_mapping(named[name], DEVICE)
        metrics = residual_metrics(X, Y, A, b)
        rows.append(
            {
                "map": name,
                "rmse": metrics["rmse"],
                "cosine": metrics["mean_cosine_sim"],
            }
        )
    return pd.DataFrame(rows)


def join_run(
    stitching: pd.DataFrame, aligned: pd.DataFrame, maps: list[str], dataset: str
) -> pd.DataFrame:
    """Join one run's stitching and alignment rows on the map name."""
    stitched = stitching.assign(
        dataset=dataset,
        map=stitching["model"].str.removeprefix("Stitched - ").str.removeprefix("A_"),
    ).rename(columns={"agreement_with_target": "agreement"})
    kept = stitched[stitched["map"].isin([*ENDPOINTS, *maps])].drop(columns="model")
    return kept.merge(aligned, on="map", how="left")


def mlp_h5_paths(run_dir: Path, cfg: MlpRunConfig) -> tuple[Path, Path]:
    """Return the source and target activation files of one MLP run."""
    stem = f"run_{cfg.run_idx}"
    return (
        run_dir / f"{stem}_source_idx{cfg.src_layer_idx}.h5",
        run_dir / f"{stem}_target_idx{cfg.tgt_layer_idx}.h5",
    )


def evaluate_mlp_run(run_dir: Path, maps: list[str]) -> pd.DataFrame:
    """Return every metric of one MLP run."""
    cfg = mlp_config(run_dir)
    src_h5, tgt_h5 = mlp_h5_paths(run_dir, cfg)
    aligned = alignment(
        src_h5,
        cfg.src_layer_idx,
        tgt_h5,
        cfg.tgt_layer_idx,
        mlp_map_paths(run_dir, cfg),
        maps,
    )
    return join_run(mlp_stitching(run_dir), aligned, maps, cfg.experiment_name)


def evaluate_resnet_run(
    run_dir: Path, params_path: Path, maps: list[str]
) -> pd.DataFrame:
    """Return every metric of one ResNet run."""
    cfg = resnet_config(run_dir, params_path)
    layer = cfg.cut_layer_src
    src_h5, tgt_h5 = a_activations(cfg.source_model, cfg.target_model, layer)
    aligned = alignment(
        src_h5, layer, tgt_h5, layer, resnet_map_paths(run_dir, params_path), maps
    )
    return join_run(resnet_stitching(run_dir, params_path), aligned, maps, "watermark")


def save_part(
    run_dir: Path, parts: Path, evaluate: Callable[[Path], pd.DataFrame]
) -> None:
    """Evaluate one run unless an earlier job already finished it."""
    part = parts / (run_dir.as_posix().strip("/").replace("/", "__") + ".csv")
    if part.exists():
        logger.info(f"already evaluated: {run_dir}")
        return
    logger.info(f"evaluating: {run_dir}")
    # Renamed once complete, so a job killed mid-write never leaves a partial part.
    tmp = part.with_suffix(".tmp")
    evaluate(run_dir).to_csv(tmp, index=False)
    tmp.replace(part)


def write_tables(parts: Path, output_dir: Path) -> None:
    """Write one CSV per metric and dataset from the per-run parts."""
    frames = [pd.read_csv(path) for path in sorted(parts.glob("*.csv"))]
    for metric, dataset, name in OUTPUTS:
        selected = [f for f in frames if f["dataset"].iloc[0] == dataset]
        if not selected:
            logger.warning(f"no {dataset} runs: skipping {name}")
            continue
        rows = pd.concat(selected)
        others = [m for m in METRICS if m != metric]
        table = rows.drop(columns=[*others, "dataset"]).dropna(subset=[metric])
        save_table(table, output_dir / name, f"{metric} of {dataset}")


def main(args: ModelAlignmentParameters) -> None:
    """Evaluate every run and write the CSV tables."""
    mlp_dirs = mlp_run_dirs(args.mlp_roots, args.mlp_variants)
    resnet_dirs = resnet_run_dirs(args.resnet_roots)
    if not mlp_dirs and not resnet_dirs:
        raise SystemExit("No MLP runs or ResNet folders found under the given roots")
    if missing := [
        str(path)
        for run_dir in mlp_dirs
        for path in mlp_h5_paths(run_dir, mlp_config(run_dir))
        if not path.exists()
    ]:
        raise SystemExit("Missing MLP activations:\n  " + "\n  ".join(missing))
    logger.info(
        f"device: {DEVICE}; {len(mlp_dirs)} MLP runs, {len(resnet_dirs)} ResNet folders"
    )

    parts = args.output_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for run_dir in mlp_dirs:
        save_part(run_dir, parts, partial(evaluate_mlp_run, maps=args.maps))
    for run_dir in resnet_dirs:
        save_part(
            run_dir,
            parts,
            partial(
                evaluate_resnet_run, params_path=args.resnet_params, maps=args.maps
            ),
        )
    write_tables(parts, args.output_dir)
    shutil.rmtree(parts)


if __name__ == "__main__":
    run_cli(main, ModelAlignmentParameters)
