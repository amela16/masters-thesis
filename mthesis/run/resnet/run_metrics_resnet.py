from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from loguru import logger
from pydantic import PositiveFloat
from timm.data.imagenet_info import ImageNetInfo
from torch.utils.data import DataLoader

from mthesis.config import Split
from mthesis.metrics.a_diagnostics import diagnose_A
from mthesis.metrics.probe_comparison.acc_table import stitching_table
from mthesis.metrics.probe_comparison.cosine_sim_table import compute_cosine_sim_table
from mthesis.metrics.probe_comparison.dot_prod_table import compute_dot_prod
from mthesis.metrics.probe_comparison.roc_auc_table import compute_auc
from mthesis.metrics.representation_alignment import (
    compute_representation_alignment_table,
)
from mthesis.metrics.resnet_eval import filter_steer_keys, steer_keys
from mthesis.metrics.steering.model_steering_resnet import (
    DEFAULT_ALPHA_MAX,
    compute_model_steering,
    compute_source_model_steering,
    save_steering_npz,
    steering_long_table,
    subset_summary_table,
)
from mthesis.metrics.steering.probe_steering import compute_probe_steering
from mthesis.models.vision_models.resnet import (
    CUT_LAYER_BY_IDX,
    TRUCK_CLASSES_WNID,
    Transform,
    load_resnet,
    load_vision_model_config,
)
from mthesis.models.vision_models.stitched_resnet import StitchedResNet
from mthesis.preprocess.compute_activations import binary_loader, predict_labels
from mthesis.preprocess.load_activations import get_activations_binary_loaders
from mthesis.preprocess.load_images import list_class_image_paths
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.parameters import ResnetEvalStageParameters
from mthesis.run.common.stage import Stage
from mthesis.run.config import (
    ACTIVATIONS_ROOT_RESNET,
    activation_files,
    check_files_exist,
    ckpts_output_dir,
    extra_map_files,
    load_extra_map_specs,
    model_files,
)
from mthesis.transfer.concept_vectors import build_concept_vectors, random_probe_like
from mthesis.utils.loaders import (
    concept_vectors_to_tensors,
    gather_xy,
    load_affine_mapping,
)
from mthesis.utils.save import save_affine_mapping, save_table

# Defaults -- main() overrides all three from cut_layer.
CUT_LAYER_SRC = 3
CUT_LAYER_TGT = 3
CUT_LAYER = CUT_LAYER_BY_IDX[CUT_LAYER_SRC]
DEFAULT_PARAMS = Path("params/resnet/vary_data_fix_models.json")
RANDOM_BASELINE_SEED = 0

IMAGENET_TORCHVISION_ROOT = Path("/home/space/datasets/imagenet_torchvision/data")
IMAGENET_VAL_DATA = IMAGENET_TORCHVISION_ROOT / "val"  # one subfolder per WNID

# Classes steered towards for items 4 (tow truck) and 5 (multiclass), sourced
# from IMAGENET_VAL_DATA (per-class images).
# The whole garbage-truck confusion set, which is also the restricted label
# space of the subset steering metrics. The four neighbours are the classes we
# steer *from*; garbage truck itself is the own-class control -- its images
# already sit at the target label, so its sweep says what steering does to
# images that need no steering (how far the direction can be pushed before it
# destroys a prediction that was already correct).
STEER_CLASSES: dict[str, tuple[int, str]] = dict(TRUCK_CLASSES_WNID)


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def _make_identity_baseline(A_ls_path: Path, output_dir: Path) -> dict[str, Path]:
    """Save+return {"identity": path} when A is square (a random baseline is
    a configurable extra map now -- see ``extra_maps`` in the params JSON).
    """
    A_ls, _, _, _ = load_affine_mapping(filename=A_ls_path, device=torch.device("cpu"))
    d_tgt, d_src = A_ls.shape

    if d_src != d_tgt:
        return {}

    identity_path = output_dir / "A_identity.npz"
    save_affine_mapping(
        A=torch.eye(d_tgt), b=torch.zeros(d_tgt), filename=identity_path
    )
    return {"identity": identity_path}


def _add_concept_vector_baselines(concept_vectors: dict, seed: int) -> dict:
    """Norm-matched random directions for v_S/v_T -- the concept-vector negative control."""
    v_S, b_S = concept_vectors["v_S"]
    v_T, b_T = concept_vectors["v_T"]
    concept_vectors["v_S_random"] = random_probe_like(v_S, b_S, seed=seed)
    concept_vectors["v_T_random"] = random_probe_like(v_T, b_T, seed=seed + 1)
    return concept_vectors


# ---------------------------------------------------------------------------
# 2. AUC on the garbage-truck validation-set activations
# ---------------------------------------------------------------------------
VAL_SPLITS: tuple[Split, ...] = ("val", "test")


def _val_loader(
    h5_path: Path, layer_idx: int, split: Split, device: torch.device
) -> DataLoader:
    with h5py.File(h5_path, "r") as f:
        acts = torch.from_numpy(f[split][f"layer_{layer_idx}"][:])  # type: ignore[index]
        y = np.array(f[split]["y"])  # type: ignore[index]
    return binary_loader(acts, y, device)


def compute_roc_table_val(
    concept_vectors: dict,
    source_val_h5: Path,
    target_val_h5: Path,
    A_ortho_path: Path,
    A_ls_path: Path,
    device: torch.device,
    save_path: Path,
    extra_map_paths: dict[str, Path] | None = None,
) -> pd.DataFrame:
    """ROC-AUC on the imagenet garbage-truck val/test splits (with and without watermark on it)."""
    cv = concept_vectors_to_tensors(concept_vectors, device)

    maps = {
        "ortho": load_affine_mapping(filename=A_ortho_path, device=device)[:2],
        "ls": load_affine_mapping(filename=A_ls_path, device=device)[:2],
    }
    for name, path in (extra_map_paths or {}).items():
        maps[name] = load_affine_mapping(filename=path, device=device)[:2]

    records: list[dict] = []

    for split in VAL_SPLITS:
        src_loader = _val_loader(source_val_h5, CUT_LAYER_SRC, split, device)
        tgt_loader = _val_loader(target_val_h5, CUT_LAYER_TGT, split, device)
        X_src, y_src = gather_xy(src_loader, device)
        X_tgt, y_tgt = gather_xy(tgt_loader, device)

        def add(
            name: str,
            y: torch.Tensor,
            X: torch.Tensor,
            data_label: str,
            split: Split = split,
        ) -> None:
            if name not in cv:
                return
            v, b = cv[name]
            records.append(
                {
                    "split": split,
                    "classifier": name,
                    "data": data_label,
                    "roc_auc": compute_auc(y, X, v, b),
                }
            )

        for name in ("v_S", "vmean_S", "v_S_random"):
            add(name, y_src, X_src, "source data")
        for name in ("v_T", "vmean_T", "v_T_random"):
            add(name, y_tgt, X_tgt, "target data")

        for map_name, (A, bA) in maps.items():
            X_transferred = X_src @ A.T + bA
            add("v_T", y_src, X_transferred, f"transferred source data ({map_name})")
            add(
                "vmean_T", y_src, X_transferred, f"transferred source data ({map_name})"
            )
            for prefix in ("v_fwd", "v_geo", "vmean_fwd", "vmean_geo"):
                key = f"{prefix}_{map_name}"
                add(key, y_tgt, X_tgt, "target data")
                add(key, y_src, X_transferred, "transferred source data")

    df = pd.DataFrame(records, columns=["split", "classifier", "data", "roc_auc"])
    save_table(df, save_path, "ROC-AUC table (val/test splits)")
    return df


# ---------------------------------------------------------------------------
# 3. Classifier steering on the watermark-coverage CV test split
# ---------------------------------------------------------------------------
def _cv_split_loader(
    h5_path: Path, layer_idx: int, split: Split, device: torch.device
) -> DataLoader:
    with h5py.File(h5_path, "r") as f:
        acts = torch.from_numpy(f[split][f"layer_{layer_idx}"][:])  # type: ignore[index]
        y = np.array(f[split]["y"])  # type: ignore[index]
    return binary_loader(acts, y, device)


def compute_classifier_steering(
    concept_vectors: dict,
    target_cv_path: Path,
    target_clf_path: Path,
    device: torch.device,
) -> dict:
    loaders = {"test": _cv_split_loader(target_cv_path, CUT_LAYER_TGT, "test", device)}
    return compute_probe_steering(
        concept_vectors=concept_vectors,
        tgt_acts_loaders_binarylabels=loaders,
        tgt_clf_path=target_clf_path,
        device=device,
    )


STITCHING_N_PER_CLASS = 5
STITCHING_SEED = 0


def _imagenet_val_sample() -> tuple[list[Path], torch.Tensor]:
    """Class-stratified sample of IMAGENET_VAL_DATA with ImageNet-1k labels."""
    # Look up by WNID rather than trusting the folder order, so a val mirror
    # missing classes still lines up with the pretrained logits.
    label_of = {
        wnid: idx
        for idx, wnid in enumerate(ImageNetInfo(subset="imagenet-1k").label_names())
    }
    rng = np.random.default_rng(STITCHING_SEED)
    paths: list[Path] = []
    labels: list[int] = []
    for class_dir in sorted(p for p in IMAGENET_VAL_DATA.iterdir() if p.is_dir()):
        class_paths = list_class_image_paths(class_dir)
        n = min(STITCHING_N_PER_CLASS, len(class_paths))
        chosen = sorted(rng.choice(len(class_paths), size=n, replace=False).tolist())
        paths += [class_paths[i] for i in chosen]
        labels += [label_of[class_dir.name]] * n
    return paths, torch.tensor(labels)


def compute_stitching(
    src_model: torch.nn.Module,
    src_transform: Transform,
    tgt_model: torch.nn.Module,
    tgt_transform: Transform,
    map_paths: dict[str, Path],
    cut_layer: str,
    device: torch.device,
    save_path: Path,
) -> pd.DataFrame:
    """Top-1 accuracy and agreement with the target of source, target and every
    stitched model (one per map, incl. baselines), on one class-stratified
    sample of the labelled ImageNet VAL split (A is fitted on TRAIN).
    """
    img_paths, labels = _imagenet_val_sample()
    logger.info(f"Model stitching: {len(img_paths)} images from {IMAGENET_VAL_DATA}")

    # Stitched models start from raw images -> use the SOURCE transform.
    src_side: dict[str, torch.nn.Module] = {"Source": src_model} | {
        f"Stitched - {name}": StitchedResNet(
            src_model, tgt_model, path, cut_layer, device
        )
        for name, path in map_paths.items()
    }
    preds = predict_labels(
        {"Target": tgt_model}, tgt_transform, img_paths, device
    ) | predict_labels(src_side, src_transform, img_paths, device)
    df = stitching_table(preds, labels)
    save_table(df, save_path, "model stitching accuracy/agreement table (val split)")
    return df


# ---------------------------------------------------------------------------
# A diagnostics (conditioning/residuals, incl. the A_random / A_identity baselines)
# ---------------------------------------------------------------------------
def compute_a_diagnostics(
    map_paths: dict[str, Path],
    src_A_path: Path,
    tgt_A_path: Path,
    src_clf_path: Path,
    device: torch.device,
    save_path: Path,
) -> pd.DataFrame:
    rows = []
    for name, A_path in map_paths.items():
        df = diagnose_A(
            A_path=A_path,
            src_h5_path=src_A_path,
            tgt_h5_path=tgt_A_path,
            src_layer_idx=CUT_LAYER_SRC,
            tgt_layer_idx=CUT_LAYER_TGT,
            src_clf_path=src_clf_path,
            device=device,
        )
        row = df.iloc[0].to_dict()
        row["map_type"] = name
        rows.append(row)
    df_all = pd.DataFrame(rows)
    save_table(df_all, save_path, "A diagnostics table")
    return df_all


class MetricsResnetParameters(ResnetEvalStageParameters):
    params_path: Path = DEFAULT_PARAMS
    """extra_maps config JSON (must match the one run_train_cavs_affinemaps_resnet used)."""
    normalize_a: bool = False
    """Match a normalize_a fitting run: reads the '..._normalized' ckpts subtree."""
    steer_maps: list[str] | None = None
    """Map names whose transferred vectors get a causal alpha sweep (default: every fitted map). The sweep
    costs one forward pass per (vector, alpha, image), so restrict it to the maps whose steering you plot.
    The ROC-AUC / cosine / A-diagnostics tables always cover every map."""
    alpha_max: PositiveFloat = DEFAULT_ALPHA_MAX
    """Largest |alpha| of the target-model steering sweep, a raw distance in the target's activation space.
    The source-model sweep keeps the default grid."""


def main(params: MetricsResnetParameters) -> None:
    """ResNet pipeline stage 3: compute metrics."""
    steer_maps = params.steer_maps

    global CUT_LAYER_SRC, CUT_LAYER_TGT, CUT_LAYER
    CUT_LAYER_SRC = CUT_LAYER_TGT = params.cut_layer
    CUT_LAYER = CUT_LAYER_BY_IDX[params.cut_layer]

    cfg = load_vision_model_config(params.vision_model)
    SOURCE_MODEL = cfg["source"]["model_name"]
    TARGET_MODEL = cfg["target"]["model_name"]
    logger.info(f"source model: {SOURCE_MODEL}, target model: {TARGET_MODEL}")
    OUTPUT_DIR = ckpts_output_dir(
        src_model=SOURCE_MODEL,
        tgt_model=TARGET_MODEL,
        src_idx=CUT_LAYER_SRC,
        tgt_idx=CUT_LAYER_TGT,
        normalized=params.normalize_a,
        clean_neg_frac=params.clean_neg_frac,
        probe_pool=params.probe_pool,
        cv_classes=params.cv_classes,
    )

    device = DEVICE
    acts = activation_files(
        activation_root=ACTIVATIONS_ROOT_RESNET,
        src_model=SOURCE_MODEL,
        tgt_model=TARGET_MODEL,
        src_idx=CUT_LAYER_SRC,
        tgt_idx=CUT_LAYER_TGT,
        clean_neg_frac=params.clean_neg_frac,
        probe_pool=params.probe_pool,
        cv_classes=params.cv_classes,
        eval_clean_neg_frac=params.eval_clean_neg_frac,
        eval_probe_pool=params.eval_probe_pool,
    )
    model_paths = model_files(OUTPUT_DIR)
    extra_map_specs = load_extra_map_specs(params.params_path)
    configured_extra_paths = extra_map_files(OUTPUT_DIR, extra_map_specs)
    if steer_maps is not None:
        # A misspelled name is silent otherwise: it just matches no key and
        # quietly drops that map's curves from the npz.
        fitted = ["ls", "ortho", *extra_map_specs]
        if "identity" not in fitted:
            fitted.append("identity")
        unknown = [m for m in steer_maps if m not in fitted]
        if unknown:
            raise SystemExit(
                f"steer_maps: unknown map name(s) {unknown}; this run fits "
                f"{fitted} (from {params.params_path})"
            )
    check_files_exist(
        {**acts, **model_paths, **configured_extra_paths},
        produced_by="run_generate_activation_files_resnet and run_train_cavs_affinemaps_resnet",
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # A configured "identity" extra map (fitted by stage 2) replaces the
    # hardcoded baseline instead of being silently overridden by it.
    identity_baseline = (
        {}
        if "identity" in extra_map_specs
        else _make_identity_baseline(model_paths["A_ls"], OUTPUT_DIR)
    )
    extra_map_paths = {
        name: configured_extra_paths[f"A_{name}"] for name in extra_map_specs
    } | identity_baseline

    concept_vectors = build_concept_vectors(
        src_clf_path=model_paths["source_clf"],
        tgt_clf_path=model_paths["target_clf"],
        A_ortho_path=model_paths["A_ortho"],
        A_ls_path=model_paths["A_ls"],
        device=device,
        src_vmean_path=model_paths["source_vmean"],
        tgt_vmean_path=model_paths["target_vmean"],
        extra_map_paths=extra_map_paths,
    )
    concept_vectors = _add_concept_vector_baselines(
        concept_vectors, seed=RANDOM_BASELINE_SEED
    )

    # ---- 2. AUC on garbage-truck val/test-split activations ----------------
    compute_roc_table_val(
        concept_vectors=concept_vectors,
        source_val_h5=acts["source_val"],
        target_val_h5=acts["target_val"],
        A_ortho_path=model_paths["A_ortho"],
        A_ls_path=model_paths["A_ls"],
        device=device,
        save_path=OUTPUT_DIR / "rocauc_val.csv",
        extra_map_paths=extra_map_paths,
    )

    # ---- Cosine sim + dot product (architecture-agnostic, over the CV splits) ----
    src_cv_loaders = get_activations_binary_loaders(
        pos_class={1},
        neg_class={0},
        h5_path=acts["source_cv"],
        layer_idx=CUT_LAYER_SRC,
        center=False,
        device=device,
    )
    tgt_cv_loaders = get_activations_binary_loaders(
        pos_class={1},
        neg_class={0},
        h5_path=acts["target_cv"],
        layer_idx=CUT_LAYER_TGT,
        center=False,
        device=device,
    )
    compute_cosine_sim_table(
        concept_vectors=concept_vectors,
        src_acts_loaders=src_cv_loaders,
        tgt_acts_loaders=tgt_cv_loaders,
        A_ortho_path=model_paths["A_ortho"],
        A_ls_path=model_paths["A_ls"],
        save_path=OUTPUT_DIR / "cosine_sim.csv",
        device=device,
        extra_map_paths=extra_map_paths,
    )
    compute_dot_prod(
        concept_vectors=concept_vectors,
        save_path=OUTPUT_DIR / "dot_prod.csv",
        device=device,
        extra_map_names=list(extra_map_paths.keys()),
    )
    compute_representation_alignment_table(
        architecture_type=f"{SOURCE_MODEL}_{TARGET_MODEL}",
        src_acts_loaders=src_cv_loaders,
        tgt_acts_loaders=tgt_cv_loaders,
        A_ortho_path=model_paths["A_ortho"],
        A_ls_path=model_paths["A_ls"],
        save_path=OUTPUT_DIR / "repr_alignment.csv",
        device=device,
        extra_map_paths=extra_map_paths,
    )

    # ---- 3. Classifier steering on the CV test split ------------------------
    clf_steer = compute_classifier_steering(
        concept_vectors, acts["target_cv"], model_paths["target_clf"], device
    )
    np.savez(
        OUTPUT_DIR / "clf_steering.npz",
        alphas=clf_steer["alphas"],
        **{f"curve__{k}": np.asarray(v) for k, v in clf_steer["curves"].items()},  # type: ignore
    )
    logger.info(f"Saved {OUTPUT_DIR / 'clf_steering.npz'}")

    # ---- Load the two pretrained ResNets (for stitching + model steering) ---
    src_model, src_transform = load_resnet(SOURCE_MODEL, device)
    tgt_model, tgt_transform = load_resnet(TARGET_MODEL, device)

    # ---- 1. Model stitching: accuracy + agreement on the val split ----------
    stitching_maps = {
        "ls": model_paths["A_ls"],
        "ortho": model_paths["A_ortho"],
        **extra_map_paths,
    }
    compute_stitching(
        src_model,
        src_transform,
        tgt_model,
        tgt_transform,
        stitching_maps,
        CUT_LAYER,
        device,
        save_path=OUTPUT_DIR / "stitching.csv",
    )

    # ---- 4 + 5. Model steering (tow truck + multiclass) -----------------------
    target_steer_keys = filter_steer_keys(steer_keys(concept_vectors), steer_maps)
    if steer_maps is not None:
        logger.info(
            f"[model steering] steer_maps={','.join(steer_maps)}: sweeping "
            f"{len(target_steer_keys)} of {len(steer_keys(concept_vectors))} "
            "target-space directions"
        )
    steer_results = compute_model_steering(
        concept_vectors=concept_vectors,
        tgt_model=tgt_model,
        tgt_transform=tgt_transform,
        steer_classes=STEER_CLASSES,
        imagenet_val_dir=IMAGENET_VAL_DATA,
        cut_layer=CUT_LAYER,
        device=device,
        keys=target_steer_keys,
        alpha_max=params.alpha_max,
    )
    for name, result in steer_results.items():
        save_steering_npz(result, OUTPUT_DIR / f"model_steering_{name}.npz")
    if steer_results:
        save_table(
            subset_summary_table(steer_results),
            OUTPUT_DIR / "model_steering_truck_subset.csv",
            msg="truck-subset steering summary",
        )
        # The uncollapsed sweeps alongside the collapsed scalars: the peak /
        # min the subset table stores hide the shape of the curve (narrow
        # band then off-manifold decay vs monotone saturation), which is what
        # separates real steering from a degenerate representation.
        save_table(
            steering_long_table(steer_results),
            OUTPUT_DIR / "model_steering_target.csv",
            msg="target-model steering sweep",
        )

    # ---- Source-model steering (own-model reference for 4 + 5) --------------
    # Same sweep on the source model along the source-space directions
    # (v_S / vmean_S / v_S_random), so no A-map is involved. Written as one
    # long CSV -- a row per (steer class, direction, alpha) carrying both the
    # 1000-class fraction/rank and the restricted five-class ones.
    src_steer_results = compute_source_model_steering(
        concept_vectors=concept_vectors,
        src_model=src_model,
        src_transform=src_transform,
        steer_classes=STEER_CLASSES,
        imagenet_val_dir=IMAGENET_VAL_DATA,
        cut_layer=CUT_LAYER,
        device=device,
    )
    if src_steer_results:
        save_table(
            steering_long_table(src_steer_results),
            OUTPUT_DIR / "model_steering_source.csv",
            msg="source-model steering sweep",
        )

    # ---- A diagnostics (conditioning/residuals, incl. baselines) -------------
    compute_a_diagnostics(
        map_paths=stitching_maps,
        src_A_path=acts["source_A"],
        tgt_A_path=acts["target_A"],
        src_clf_path=model_paths["source_clf"],
        device=device,
        save_path=OUTPUT_DIR / "a_diagnostics.csv",
    )

    logger.info(f"Done. Metric files written to {OUTPUT_DIR}")


class MetricsResnetStage(Stage[MetricsResnetParameters]):
    def output_dir(self) -> Path:
        return self.params.ckpts_dir(self.params.normalize_a)

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(MetricsResnetStage)
