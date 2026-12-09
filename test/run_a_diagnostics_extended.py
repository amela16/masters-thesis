"""Run the extended diagnose_A (v_S/v_fwd singular-direction alignment) on a
local ckpts/resnet/<pair>/ directory copied from the cluster.

Only needs A_*.npz + source_clf.joblib/target_clf.joblib + the per-run
extra_maps_<hash>/extra_maps_config.json (for delta/cond_target) -- no .h5
activation files required, the per-split residual metrics are just skipped
if they're missing.

Output
------
One CSV **per (architecture, cut-layer) combination**, written into the
config dir and **overwritten on every run** (never appended / merged):

    ckpts/resnet/<pair>/a_diagnostics_<arch>_layer<cut>.csv

e.g. ``a_diagnostics_resnet18_layer3.csv``, ``a_diagnostics_resnet50_layer3.csv``.
(If the source/target cut layers ever differ the tag becomes
``layer<src>_<tgt>``.)  Every row's spectral columns (``A_fro``, ``sigma_*``,
``eig_abs_*``, ``condition_number``, ...) come from the single matrix ``A``
loaded for that ``map_type`` in that config -- there is no cross-run or
cross-matrix mixing.  Each row also carries the ``recipe_*`` columns
describing how that ``A`` was trained (ridge alpha, ortho method, the
calibrated specfloor/cond hyperparameters, seeds, cut layer, ...).
"""

import json
from pathlib import Path

import pandas as pd

from mthesis.metrics.a_diagnostics import diagnose_A

# --- static training recipe (see mthesis/run/resnet/run_train_cavs_affinemaps_resnet.py
#     + train_ridge_regression_mapping.py / train_ortho_mapping.py) ---
LS_RIDGE_ALPHA = 1e-2  # train_affine_mapping_with_ridge(alpha=1e-2)
AFFINE_BATCH_SIZE = 4096  # AFFINE_BATCH_SIZE in the training stage
FIT_TRAIN_SPLIT = (
    "train"  # A_ls/A_ortho/extras fit on the "train" split of source_A/target_A
)
ORTHO_METHOD = "orthogonal_procrustes_centered"  # SVD of centered cross-covariance
SPECFLOOR_BASE = "A_ls"  # specfloor/cond are post-hoc spectral edits of A_ls
COND_BASE = "A_ls"

# config dir -> friendly label (kept in sync with test/plot_a_eigenvalue_tables.py)
RESNET_CONFIGS = [
    ("ckpts/resnet/resnet18.a1_in1k_resnet18.tv_in1k_3_3", "ResNet18  a1 -> tv"),
    ("ckpts/resnet/resnet18.tv_in1k_resnet18.a1_in1k_3_3", "ResNet18  tv -> a1"),
    ("ckpts/resnet/resnet34.a1_in1k_resnet34.tv_in1k_3_3", "ResNet34  a1 -> tv"),
    ("ckpts/resnet/resnet50.a1_in1k_resnet50.tv_in1k_3_3", "ResNet50  a1 -> tv"),
]


def _latest_extra_maps_dir(output_dir: Path) -> Path | None:
    candidates = sorted(
        output_dir.glob("extra_maps_*"),
        key=lambda p: (p / "extra_maps_config.json").stat().st_mtime,
    )
    return candidates[-1] if candidates else None


def _parse_arch_cut(output_dir: Path, cfg: dict | None) -> tuple[str, int, int]:
    """(architecture, cut_layer_src, cut_layer_tgt) for the config dir.

    Primary source is the extra_maps_config.json (authoritative); the dir
    name (``<arch>.<srcvar>_<arch>.<tgtvar>_<cutsrc>_<cuttgt>``) is the
    fallback so this still works without an extra_maps dir.
    """
    name = output_dir.name
    arch = name.split(".")[0] if "." in name else name.split("_")[0]
    cut_src = cut_tgt = None
    parts = name.split("_")
    if len(parts) >= 2 and parts[-1].isdigit() and parts[-2].isdigit():
        cut_src, cut_tgt = int(parts[-2]), int(parts[-1])
    if cfg is not None:
        vm = str(cfg.get("vision_model", "")).split("_")[0]
        if vm.startswith("resnet"):
            arch = vm
        cut_src = int(cfg.get("cut_layer_src", cut_src if cut_src is not None else 3))
        cut_tgt = int(
            cfg.get("cut_layer_tgt", cut_tgt if cut_tgt is not None else cut_src)
        )
    if cut_src is None:
        cut_src = 3
    if cut_tgt is None:
        cut_tgt = cut_src
    return arch, cut_src, cut_tgt


def diagnostics_csv_path(
    output_dir: Path, arch: str, cut_src: int, cut_tgt: int
) -> Path:
    layer_tag = f"layer{cut_src}" if cut_src == cut_tgt else f"layer{cut_src}_{cut_tgt}"
    return Path(output_dir) / f"a_diagnostics_{arch}_{layer_tag}.csv"


def _base_recipe(
    output_dir: Path,
    arch: str,
    cut_src: int,
    cut_tgt: int,
    cfg: dict | None,
    extra_maps_dir: Path | None,
) -> dict:
    """Config-level training recipe, identical for every row in the file."""
    recipe = {
        "recipe_arch": arch,
        "recipe_cut_layer_src": cut_src,
        "recipe_cut_layer_tgt": cut_tgt,
        "recipe_fit_train_split": FIT_TRAIN_SPLIT,
        "recipe_affine_batch_size": AFFINE_BATCH_SIZE,
        "recipe_ls_ridge_alpha": LS_RIDGE_ALPHA,
        "recipe_ortho_method": ORTHO_METHOD,
        "recipe_normalized_activations": "normalized" in output_dir.name,
        "recipe_extra_maps_config": str(extra_maps_dir / "extra_maps_config.json")
        if extra_maps_dir is not None
        else "",
    }
    if cfg is not None:
        for k in (
            "params_path",
            "vision_model",
            "source_model",
            "target_model",
            "cv_split_seed",
            "random_baseline_seed",
        ):
            if k in cfg:
                recipe[f"recipe_{k}"] = cfg[k]
    return recipe


def _map_recipe(name: str, spec: dict | None) -> dict:
    """Per-map training recipe (specfloor delta/lam, cond targets, seed, ...)."""
    out: dict = {"recipe_map_type": name}
    if name in ("ls", "ortho"):
        out["recipe_map_fit"] = "ridge_regression" if name == "ls" else ORTHO_METHOD
        return out
    if spec is None:
        return out
    out["recipe_map_fit"] = spec.get("type", name)
    if name == "specfloor":
        out["recipe_map_base"] = SPECFLOOR_BASE
        out["recipe_map_delta"] = spec.get("delta")
        out["recipe_map_lam"] = spec.get("lam")
    elif name == "cond":
        out["recipe_map_base"] = COND_BASE
        out["recipe_map_cond_target"] = spec.get("cond_target")
        out["recipe_map_cond_min"] = spec.get("cond_min")
        out["recipe_map_cond_max"] = spec.get("cond_max")
    elif name == "random":
        out["recipe_map_seed"] = spec.get("seed")
    return out


def run_a_diagnostics_extended(
    output_dir: Path, extra_maps_dir: Path | None = None
) -> pd.DataFrame:
    output_dir = Path(output_dir)
    src_clf_path = output_dir / "source_clf.joblib"
    tgt_clf_path = output_dir / "target_clf.joblib"

    map_paths = {
        "ls": output_dir / "A_ls.npz",
        "ortho": output_dir / "A_ortho.npz",
    }
    deltas: dict[str, float] = {}
    cond_targets: dict[str, float] = {}
    map_specs: dict[str, dict] = {}

    extra_maps_dir = extra_maps_dir or _latest_extra_maps_dir(output_dir)
    cfg: dict | None = None
    if extra_maps_dir is not None:
        print(f"Using extra maps from: {extra_maps_dir}")
        loaded: dict = json.loads(
            (extra_maps_dir / "extra_maps_config.json").read_text()
        )
        cfg = loaded
        for name, spec in loaded["extra_maps"].items():
            A_path = extra_maps_dir / f"A_{name}.npz"
            if not A_path.exists():
                continue
            map_paths[name] = A_path
            map_specs[name] = spec
            if "delta" in spec:
                deltas[name] = float(spec["delta"])
            if "cond_target" in spec:
                cond_targets[name] = float(spec["cond_target"])

    arch, cut_src, cut_tgt = _parse_arch_cut(output_dir, cfg)
    base_recipe = _base_recipe(output_dir, arch, cut_src, cut_tgt, cfg, extra_maps_dir)

    # No local .h5 activations -- point at nonexistent files, per-split
    # residual metrics are skipped gracefully (see diagnose_A's try/except).
    dummy_h5 = output_dir / "no_activations.h5"

    rows = []
    for name, A_path in map_paths.items():
        # Every column below comes from this one A_path -- no cross-matrix mixing.
        df = diagnose_A(
            A_path=A_path,
            src_h5_path=dummy_h5,
            tgt_h5_path=dummy_h5,
            src_layer_idx=0,
            tgt_layer_idx=0,
            src_clf_path=src_clf_path,
            tgt_clf_path=tgt_clf_path,
            delta=deltas.get(name),
            cond_target=cond_targets.get(name),
        )
        row = df.iloc[0].to_dict()
        row["map_type"] = name
        row["arch"] = arch
        row["cut_layer_src"] = cut_src
        row["cut_layer_tgt"] = cut_tgt
        row["config_dir"] = str(output_dir)
        row.update(base_recipe)
        row.update(_map_recipe(name, map_specs.get(name)))
        rows.append(row)

    df_all = pd.DataFrame(rows)
    save_path = diagnostics_csv_path(output_dir, arch, cut_src, cut_tgt)
    # Overwrite mode: this run's rows fully replace the file; nothing from a
    # previous run survives.
    df_all.to_csv(save_path, index=False, mode="w")
    print(f"Saved {save_path}  ({len(df_all)} rows: {', '.join(df_all['map_type'])})")
    return df_all


def main():
    configs = [Path(d) for d, _ in RESNET_CONFIGS]
    # Or point at a single dir:
    # configs = [Path("ckpts/resnet/resnet50.a1_in1k_resnet50.tv_in1k_3_3")]

    summary_cols = [
        "map_type",
        "condition_number",
        "sigma_min",
        "sigma_max",
        "v_S_sigma_weighted_mean",
        "v_S_energy_frac_bottom_decile",
        "v_fwd_cos_vT",
        "v_S_energy_frac_below_delta",
        "v_fwd_below_delta_cos_vT",
        "v_S_energy_frac_below_condfloor",
        "v_fwd_below_condfloor_cos_vT",
    ]
    for output_dir in configs:
        if not output_dir.exists():
            print(f"SKIP (missing): {output_dir}")
            continue
        print(f"\n=== {output_dir} ===")
        df = run_a_diagnostics_extended(output_dir)
        print(df[[c for c in summary_cols if c in df.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
