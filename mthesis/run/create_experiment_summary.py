"""One-file summary of an experiment configuration: one row per (run, map).

Collects, for every affine map of every run, the metrics that matter when
comparing map families (ortho / ls / specfloor / cond-banded):

* spectrum of A -- smallest/largest singular value, rank, condition number
  (``sigma_max / sigma_min``, ``inf`` when numerically singular) -- recomputed
  from the saved ``A`` with the tolerances defined in
  :mod:`mthesis.models.affine_mappings.map_validation`;
* cosine similarity between raw source and target activations, and between
  the transferred source activations and the target activations (test split);
* ROC-AUC of the transferred classifiers on target data (test split);
* steering effect of the transferred classifier: ``max_alpha curve(alpha) -
  curve(0)`` of the probe-steering and model-steering sweeps;
* heatmap analysis (when the explanation scripts have run): per-run mean
  cosine/Spearman similarity of the transferred head's IG heatmap to the
  source head's, the watermark-focus mass (ResNet), and the paths of the
  heatmap image files;
* the run's seeds and the map's hyperparameters, for reproducibility.

Outputs ``experiment_summary.csv`` and ``experiment_summary.json`` (rows plus
a config block with seed lists and tolerance definitions) into the experiment's
``files_dir``. Missing inputs (e.g. explanations not run yet) leave NaN columns
and a warning; rerun this module standalone to refresh:

    python -m mthesis.run.create_experiment_summary \
        params_path=params/mlp/A_cond1_10.json experiment=loop_vs_noloop
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger

from mthesis.config import Split
from mthesis.experiments.concepts import MLP_CONCEPTS
from mthesis.models.affine_mappings import map_validation
from mthesis.models.affine_mappings.specs import dump_extra_maps
from mthesis.run.common.cli import run_cli
from mthesis.run.common.parameters import MlpStageParameters
from mthesis.utils.loaders import load_affine_mapping
from mthesis.utils.params_io import Params, load_params_from_json
from mthesis.utils.paths import extra_map_paths, get_files_dir, get_run_paths

# Steering alpha grids (must match probe_steering / model_steering). Both are
# symmetric around 0, so index len//2 is alpha = 0.
CLF_STEER_N_ALPHAS = 37
MODEL_STEER_N_ALPHAS = 159


def _steering_effect(curve: np.ndarray) -> float:
    """``max_alpha curve(alpha) - curve(alpha=0)`` of one steering sweep."""
    mid = len(curve) // 2
    return float(np.max(curve) - curve[mid])


def _lookup_cosim(df: pd.DataFrame | None, vec1: str, vec2: str) -> float:
    if df is None:
        return float("nan")
    r = df[(df["vec1"] == vec1) & (df["vec2"] == vec2)]
    if r.empty:
        r = df[(df["vec1"] == vec2) & (df["vec2"] == vec1)]
    return float(r["cosine_sim"].to_numpy()[0]) if not r.empty else float("nan")


def _lookup_roc(
    df: pd.DataFrame | None, classifier: str, data: str, split: Split = "test"
) -> float:
    if df is None:
        return float("nan")
    r = df[
        (df["split"] == split) & (df["classifier"] == classifier) & (df["data"] == data)
    ]
    return float(r["roc_auc"].to_numpy()[0]) if not r.empty else float("nan")


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        logger.warning(f"[summary] missing {path} -> NaN columns")
        return None
    return pd.read_csv(path)


def _load_npz(path: Path) -> dict[str, np.ndarray] | None:
    if not path.exists():
        logger.warning(f"[summary] missing {path} -> NaN steering columns")
        return None
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def write_experiment_summary(
    params: Params,
    arch: str,
    ckpts_root: Path = Path("ckpts"),
) -> Path:
    """Write ``experiment_summary.{csv,json}`` for one experiment config."""
    files_dir = get_files_dir(params, arch, ckpts_root)
    exp = params.experiment.name
    specs = dump_extra_maps(params.extra_maps)

    clf_steer = _load_npz(files_dir / "clf_steering.npz")
    model_steer = _load_npz(files_dir / "model_steering.npz")
    heat_df = _read_csv(files_dir / "explanations" / "heatmap_cosine_sims_all_runs.csv")
    focus_path = files_dir / "explanations" / "watermark_focus_all_runs.csv"
    focus_df = pd.read_csv(focus_path) if focus_path.exists() else None

    rows: list[dict] = []
    for run_idx in range(params.num_runs()):
        paths = get_run_paths(params, arch, run_idx, ckpts_root)
        run_dir = paths["src_h5"].parent

        cfg_path = run_dir / f"run_{run_idx}_config.json"
        run_cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

        cos_df = _read_csv(run_dir / f"run_{run_idx}_{exp}_cosim.csv")
        roc_df = _read_csv(run_dir / f"run_{run_idx}_{exp}_rocauc.csv")

        map_names = ["ls", "ortho", *extra_map_paths(paths)]
        for map_name in map_names:
            A_path = paths[f"A_{map_name}"]
            row: dict = {
                "arch": arch,
                "experiment": exp,
                "folder_name": params.folder_name,
                "run_idx": run_idx,
                "map_type": map_name,
                "map_hyperparams": json.dumps(specs.get(map_name, {})),
                "A_path": str(A_path),
                # Seeds (reproducibility audit trail).
                "src_model_data_seed": run_cfg.get("src_model_data_seed"),
                "tgt_model_data_seed": run_cfg.get("tgt_model_data_seed"),
                "A_data_seed": run_cfg.get("A_seed"),
                "src_model_seed": run_cfg.get("src_model_seed"),
                "tgt_model_seed": run_cfg.get("tgt_model_seed"),
            }

            # ---- Spectrum of A (recomputed, single source of truth) --------
            if A_path.exists():
                A, _b, _mx, _my = load_affine_mapping(
                    filename=A_path, device=torch.device("cpu")
                )
                stats = map_validation.spectral_stats(A)
                row.update(
                    {
                        "sigma_min": stats.sigma_min,
                        "sigma_max": stats.sigma_max,
                        "rank": stats.rank,
                        "is_full_rank": stats.is_full_rank,
                        "condition_number": stats.condition_number,
                        "ortho_residual": stats.ortho_residual,
                    }
                )
            else:
                logger.warning(f"[summary] missing {A_path} -> NaN spectrum")

            # ---- Activation cosine similarities (test split) ----------------
            row["cos_src_vs_tgt_acts"] = _lookup_cosim(cos_df, "m1_test", "m2_test")
            row["cos_transferred_vs_tgt_acts"] = _lookup_cosim(
                cos_df, f"transferred_{map_name}_m1_test", "m2_test"
            )

            # ---- ROC-AUC of the transferred classifiers (test split) --------
            row["roc_auc_v_fwd_on_tgt"] = _lookup_roc(
                roc_df, f"v_fwd_{map_name}", "target data"
            )
            row["roc_auc_v_geo_on_tgt"] = _lookup_roc(
                roc_df, f"v_geo_{map_name}", "target data"
            )
            row["roc_auc_vmean_fwd_on_tgt"] = _lookup_roc(
                roc_df, f"vmean_fwd_{map_name}", "target data"
            )

            # ---- Steering effect of the transferred vectors -----------------
            for label, npz in (("clf", clf_steer), ("model", model_steer)):
                for vec in (f"v_fwd_{map_name}", f"vmean_fwd_{map_name}"):
                    col = f"{label}_steering_effect_{vec.split('_')[0]}_fwd"
                    if npz is not None and vec in npz and run_idx < len(npz[vec]):
                        row[col] = _steering_effect(npz[vec][run_idx])
                    else:
                        row[col] = float("nan")

            # ---- Heatmap analysis (explanation outputs, when present) -------
            head = f"fwd_{map_name}"
            if heat_df is not None:
                sub = heat_df[
                    (heat_df["run"] == run_idx) & (heat_df["pair"] == f"src_vs_{head}")
                ]
                row["heatmap_cos_src_vs_fwd"] = (
                    float(sub["cosine_sim"].mean()) if len(sub) else float("nan")
                )
                row["heatmap_spearman_src_vs_fwd"] = (
                    float(sub["spearman"].mean())
                    if len(sub) and "spearman" in sub
                    else float("nan")
                )
            else:
                row["heatmap_cos_src_vs_fwd"] = float("nan")
                row["heatmap_spearman_src_vs_fwd"] = float("nan")

            if focus_df is not None:  # ResNet only: watermark-focus mass
                sub = focus_df[
                    (focus_df["run"] == run_idx)
                    & (focus_df["head"] == head)
                    & (focus_df["variant"] == "wm")
                ]
                row["wm_focus_fwd"] = (
                    float(sub["wm_mass_frac"].mean()) if len(sub) else float("nan")
                )

            run_expl = run_dir / "explanations"
            row["heatmap_images_dir"] = str(run_expl) if run_expl.exists() else ""
            agg_heat = files_dir / "explanations" / "heatmap_similarity.png"
            row["heatmap_summary_png"] = str(agg_heat) if agg_heat.exists() else ""

            rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = files_dir / "experiment_summary.csv"
    df.to_csv(csv_path, index=False)

    payload = {
        "config": {
            "arch": arch,
            "experiment": exp,
            "folder_name": params.folder_name,
            "src_layer_idx": params.src_layer_idx,
            "tgt_layer_idx": params.tgt_layer_idx,
            "centered": params.centered,
            "extra_maps": specs,
            "seeds": {
                "src_model_data_seeds": params.src_model_data_seeds,
                "tgt_model_data_seeds": params.tgt_model_data_seeds,
                "A_data_seeds": params.A_data_seeds,
                "src_clf_data_seeds": params.src_clf_data_seeds,
                "tgt_clf_data_seeds": params.tgt_clf_data_seeds,
                "src_model_seeds": params.src_model_seeds,
                "tgt_model_seeds": params.tgt_model_seeds,
            },
            "tolerances": {
                "rank_rel_tol": map_validation.RANK_REL_TOL,
                "sigma_min_abs": map_validation.SIGMA_MIN_ABS,
                "ortho_fro_tol": map_validation.ORTHO_FRO_TOL,
                "non_ortho_fro_min": map_validation.NON_ORTHO_FRO_MIN,
            },
            "steering_effect_definition": (
                "max over the alpha sweep of the fraction-predicted-positive "
                "curve minus its value at alpha=0; sweeps are the symmetric "
                "log grids of probe_steering (hi=101, 37 points) and "
                "model_steering (hi=150, 159 points)"
            ),
        },
        "rows": json.loads(df.to_json(orient="records")),
    }
    json_path = files_dir / "experiment_summary.json"
    json_path.write_text(json.dumps(payload, indent=2))
    logger.info(f"Saved {csv_path} and {json_path} ({len(df)} rows)")
    return csv_path


def main(args: MlpStageParameters) -> None:
    """Rebuild the summary of every concept the MLP stage parameters select."""
    for name in args.experiment_names():
        params = load_params_from_json(
            args.params_path, device=torch.device("cpu"), experiment=MLP_CONCEPTS[name]
        )
        write_experiment_summary(
            params=params, arch=args.arch_key(), ckpts_root=args.ckpts_root
        )


if __name__ == "__main__":
    run_cli(main, MlpStageParameters)
