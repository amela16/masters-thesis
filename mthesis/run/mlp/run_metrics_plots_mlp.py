"""Pipeline stage 6: aggregate per-run metrics and render the overview.

Mirrors :func:`mthesis.run.create_metrics_plots.create_metrics_plots` (``arch=
"mlp"``): writes the same ``aggregated_*.csv`` summaries and
``{model,clf}_steering.npz`` files into the experiment's ``files_dir``, then
renders the overview figures via
:mod:`mthesis.vis.overview_plots.mlp_overview_plot` and refreshes
``experiment_summary.{csv,json}`` via
:func:`mthesis.run.create_experiment_summary.write_experiment_summary`.

Unlike ``create_metrics_plots``, which takes an in-memory list of
:class:`~mthesis.run.create_metrics_files.RunMetrics`, this reads its inputs back
from the per-run CSV/``.npz`` files that :mod:`mthesis.run.mlp.run_metrics_mlp`
(stage 4) persists to disk, since that stage returns nothing in-process.

Run after ``mthesis.run.mlp.run_explainmethods_mlp``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from mthesis.config import Split
from mthesis.experiments.concepts import MLP_CONCEPTS as EXPERIMENTS
from mthesis.metrics.a_diagnostics import aggregate_a_diagnostics
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.parameters import MlpStageParameters
from mthesis.run.common.stage import Stage
from mthesis.run.create_experiment_summary import write_experiment_summary
from mthesis.utils.params_io import Params, load_params_from_json
from mthesis.utils.paths import get_files_dir, get_run_paths
from mthesis.vis.overview_plots.mlp_overview_plot import plot_metric_overview


def _aggregate(
    dfs: list[pd.DataFrame],
    group_cols: list[str],
    value_col: str,
    save_path: Path,
) -> pd.DataFrame:
    """Concatenate per-run frames and summarise ``value_col`` as mean/std/count."""
    summary = (
        pd.concat(dfs, ignore_index=True)
        .groupby(group_cols)[value_col]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary.to_csv(save_path, index=False)
    logger.info(f"Saved {save_path}")
    return summary


def _load_curves(npz_path: Path) -> dict[str, np.ndarray]:
    """Recover the ``{concept: curve}`` dict from a run_metrics_mlp steering .npz.

    run_metrics_mlp saves each run's sweep with an ``alphas``/``baseline``
    pair plus one ``curve__<name>`` entry per concept vector; this strips the
    prefix back to the plain ``{name: curve}`` shape the overview plots and
    ``create_metrics_plots``'s aggregation expect.
    """
    with np.load(npz_path) as data:
        return {
            k.removeprefix("curve__"): data[k]
            for k in data.files
            if k.startswith("curve__")
        }


def _save_steering_npz(per_run: list[dict[str, np.ndarray]], save_path: Path) -> None:
    """Stack each concept's per-run steering curves into one array and save.

    Only concepts present in *every* run are kept, so the stacked arrays are
    rectangular ``(n_runs, n_alphas)`` -- the shape the overview plotters index.
    """
    common = set(per_run[0])
    for run in per_run[1:]:
        common &= set(run)
    stacked = {
        name: np.array([run[name] for run in per_run]) for name in sorted(common)
    }
    np.savez(save_path, **stacked)  # type: ignore
    logger.info(f"Saved {save_path} ({len(stacked)} concept curves)")


def _read_run(run_idx: int, params: Params, ckpts_root: Path, arch: str) -> dict:
    """Read back one run's on-disk metrics, as written by ``run_metrics_mlp``."""
    paths = get_run_paths(params, arch, run_idx, ckpts_root)
    run_dir = paths["src_h5"].parent
    stem = f"run_{run_idx}_{params.experiment.name}"

    return {
        "df_acc": pd.read_csv(run_dir / f"run_{run_idx}_acc_all_models.csv"),
        "df_roc": pd.read_csv(run_dir / f"{stem}_rocauc.csv"),
        "df_sim": pd.read_csv(run_dir / f"{stem}_cosim.csv"),
        "df_dot": pd.read_csv(run_dir / f"{stem}_dotprod.csv"),
        "diag_rows": pd.read_csv(run_dir / f"{stem}_a_diagnostics.csv").to_dict(
            "records"
        ),
        "clf_steer": _load_curves(run_dir / f"{stem}_clf_steering.npz"),
        "model_steer": _load_curves(run_dir / f"{stem}_model_steering.npz"),
    }


def create_metrics_plots_mlp(
    params: Params,
    arch: str,
    ckpts_root: Path = Path("ckpts"),
    splits: tuple[Split, ...] = ("train", "val", "test"),
) -> Path:
    """Aggregate every run of one MLP experiment config and render the overview.

    Returns:
        The ``files_dir`` the aggregated artifacts were written to.
    """
    n_runs = params.num_runs()
    if n_runs == 0:
        raise ValueError("params.num_runs() == 0; nothing to aggregate.")
    runs = [_read_run(i, params, ckpts_root, arch) for i in range(n_runs)]

    files_dir = get_files_dir(params, arch, ckpts_root)
    files_dir.mkdir(parents=True, exist_ok=True)

    # ---- Aggregated CSV summaries -----------------------------------------
    _aggregate(
        [r["df_acc"] for r in runs],
        ["model", "split"],
        "acc",
        files_dir / "aggregated_acc_models.csv",
    )
    _aggregate(
        [r["df_roc"] for r in runs],
        ["split", "classifier", "data"],
        "roc_auc",
        files_dir / "aggregated_roc_auc_summary.csv",
    )
    _aggregate(
        [r["df_sim"] for r in runs],
        ["vec1", "vec2"],
        "cosine_sim",
        files_dir / "aggregated_cosim_summary.csv",
    )
    _aggregate(
        [r["df_dot"] for r in runs],
        ["vec1", "vec2"],
        "dot_prod",
        files_dir / "aggregated_dot_summary.csv",
    )

    # ---- Steering sweeps: {name: (n_runs, n_alphas)} arrays ----------------
    _save_steering_npz(
        [r["model_steer"] for r in runs], files_dir / "model_steering.npz"
    )
    _save_steering_npz([r["clf_steer"] for r in runs], files_dir / "clf_steering.npz")

    # ---- Affine-map diagnostics --------------------------------------------
    all_diag = [row for r in runs for row in r["diag_rows"]]
    if all_diag:
        aggregate_a_diagnostics(files_dir, all_diag)

    # ---- Render the overview -----------------------------------------------

    for split in splits:
        plot_metric_overview(split=split, files_dir=files_dir, save_path_bool=True)

    # One extra overview per configured extra map, comparing it against the
    # orthogonal map (saved as *_metric_overview*_<name>_ortho_<split>.png);
    # the default figure above covers ls vs ortho.
    for name in sorted(params.extra_maps):
        for split in splits:
            plot_metric_overview(
                split=split,
                files_dir=files_dir,
                save_path_bool=True,
                col_titles=(f"{name} A", "Ortho. A"),
                suffixes=(name, "ortho"),
            )

    # ---- One-row-per-(run, map) experiment summary (CSV + JSON) ------------
    write_experiment_summary(params=params, arch=arch, ckpts_root=ckpts_root)
    return files_dir


class MetricsPlotsMlpParameters(MlpStageParameters):
    splits: list[Split] = ["train", "val", "test"]


def main(params: MetricsPlotsMlpParameters) -> None:
    """MLP pipeline stage 6: aggregate metrics + render overview."""
    logger.info(f"device: {DEVICE}")

    for name in params.experiment_names():
        experiment_params = load_params_from_json(
            params.params_path, device=DEVICE, experiment=EXPERIMENTS[name]
        )
        logger.info(f"=== [{name}] aggregating {experiment_params.num_runs()} runs ===")
        create_metrics_plots_mlp(
            params=experiment_params,
            ckpts_root=params.ckpts_root,
            splits=tuple(params.splits),
            arch=params.arch_key(),
        )


class MetricsPlotsMlpStage(Stage[MetricsPlotsMlpParameters]):
    def output_dir(self) -> Path:
        return self.params.output_dir()

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(MetricsPlotsMlpStage)
