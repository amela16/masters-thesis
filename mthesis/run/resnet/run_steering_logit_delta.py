r"""Garbage-truck logit before vs after steering the target model at layer 3.

For every a1 <-> tv pair of ResNet-18/34/50 (the TARGET model is steered),
every truck-confusion val image x, concept direction v (unit length) and alpha:

    model.eval(), torch.no_grad()
    logits_before = model(x)                          # no steering
    logits_after  = part2(part1(x) + alpha * v)       # v added after layer3
    delta_logit   = logits_after[:, 569] - logits_before[:, 569]

569 = n03417042 "garbage truck, dustcart". Besides the garbage-truck logit
each row keeps the maximum logit over all 1000 classes (before/after), so a
positive delta can be read against how much every other class moved too.

Run from the repo root::

    python -m mthesis.run.resnet.run_steering_logit_delta
    python -m mthesis.run.resnet.run_steering_logit_delta 'vision_model=[resnet18]' \
        'directions=[vmean_T,vmean_fwd_ortho]' max_images=10
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger
from torch import nn
from torchvision.datasets.folder import default_loader

from mthesis.models.vision_models.resnet import (
    CUT_LAYER_BY_IDX,
    GARBAGE_TRUCK_IDX,
    TRUCK_CLASSES_WNID,
    Transform,
    load_resnet,
    load_vision_model_config,
    run_stages,
    stages_after,
    stages_upto,
)
from mthesis.preprocess.load_images import list_class_image_paths
from mthesis.run.common.cli import run_cli
from mthesis.run.config import (
    RANDOM_BASELINE_SEED,
    check_files_exist,
    extra_map_files,
    load_extra_map_specs,
    model_files,
    probe_pool_suffix,
)
from mthesis.run.resnet import run_negative_steering as negsteer
from mthesis.run.resnet.run_negative_steering import (
    NegativeSteeringParameters,
    resolve_output_dir,
    resolve_params,
    select_directions,
)
from mthesis.transfer.concept_vectors import build_concept_vectors, random_probe_like
from mthesis.utils.paths import get_git_root
from mthesis.utils.progress import track
from mthesis.utils.save import save_table

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# a1 -> tv (base) and tv -> a1 (robustness) of every depth
DEFAULT_VISION_MODELS = [
    f"resnet{depth}{role}" for depth in (18, 34, 50) for role in ("", "_robustness")
]
DEFAULT_ALPHA_MAX = 8.0
DEFAULT_ALPHA_STEP = 1.0
DEFAULT_BATCH_SIZE = 100

COMBINED_DIR = get_git_root() / "ckpts" / "resnet" / "steering_logit_delta"


class SteeringLogitDeltaParameters(NegativeSteeringParameters):
    vision_model: list[str] = DEFAULT_VISION_MODELS
    """params/resnet/vision_model/<name>.yaml names whose target model is steered."""
    image_root: Path = negsteer.IMAGENET_VAL_DATA
    """ImageNet val directory holding one folder per class wnid."""
    output_dir: Path = COMBINED_DIR
    """Where the per-vision-model and combined CSVs go."""


# ---------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------
@torch.no_grad()
def logit_delta_rows(
    model: nn.Module,
    transform: Transform,
    concept_vectors: dict,
    keys: list[str],
    image_paths: list[Path],
    cut_layer: str,
    alphas: np.ndarray,
    device: torch.device,
    batch_size: int = DEFAULT_BATCH_SIZE,
    class_idx: int = GARBAGE_TRUCK_IDX,
) -> pd.DataFrame:
    """One row per (image, direction, alpha): garbage-truck logit before/after."""
    model.eval()
    part1, part2 = stages_upto(cut_layer), stages_after(cut_layer)

    frames = []
    for start in track(range(0, len(image_paths), batch_size), "Steering batches"):
        chunk = image_paths[start : start + batch_size]
        x = torch.stack([transform(default_loader(str(p))) for p in chunk]).to(device)

        # Unsteered reference: the plain full forward pass.
        logits_before = model(x)  # (B, 1000)
        h = run_stages(model, x, part1)  # layer3 output, (B, C, H, W)
        # The split pass must reproduce model(x), else alpha = 0 is not the baseline.
        split = run_stages(model, h, part2)
        if not torch.allclose(split, logits_before, atol=1e-4, rtol=1e-4):
            diff = (split - logits_before).abs().max().item()
            raise RuntimeError(
                f"split forward pass differs from model(x) by {diff:.3g}"
            )

        before = logits_before[:, class_idx].cpu().numpy()
        before_max = logits_before.amax(dim=1).cpu().numpy()

        for key in keys:
            vec = np.asarray(concept_vectors[key][0]).reshape(-1)
            vec = vec / (np.linalg.norm(vec) + 1e-8)  # unit L2
            v = torch.tensor(vec, dtype=torch.float32, device=device).view(1, -1, 1, 1)

            for alpha in alphas:
                logits_after = run_stages(model, h + float(alpha) * v, part2)
                after = logits_after[:, class_idx].cpu().numpy()
                frames.append(
                    pd.DataFrame(
                        {
                            "image": [p.name for p in chunk],
                            "direction": key,
                            "alpha": float(alpha),
                            "logit_before": before,
                            "logit_after": after,
                            "delta_logit": after - before,
                            "max_logit_before": before_max,
                            "max_logit_after": logits_after.amax(dim=1).cpu().numpy(),
                            "pred_after": logits_after.argmax(dim=1).cpu().numpy(),
                        }
                    )
                )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# One model pair
# ---------------------------------------------------------------------------
def run_vision_model(
    vision_model: str, args: SteeringLogitDeltaParameters, device: torch.device
) -> pd.DataFrame:
    """Sweep one ``params/resnet/vision_model/<name>.yaml`` pair's target model."""
    cfg = load_vision_model_config(vision_model)
    src_model_name = cfg["source"]["model_name"]
    tgt_model_name = cfg["target"]["model_name"]
    cut_layer = CUT_LAYER_BY_IDX[args.cut_layer]
    logger.info(
        f"=== {vision_model}: {src_model_name} -> {tgt_model_name} (steer {cut_layer}) ==="
    )

    output_dir = resolve_output_dir(src_model_name, tgt_model_name, args)
    params_path = resolve_params(vision_model, args)
    extra_map_specs = load_extra_map_specs(params_path)
    model_paths = model_files(output_dir)

    # Map paths are hashed from the whole extra_maps block; only swept maps must exist.
    all_map_paths = extra_map_files(output_dir, extra_map_specs)
    swept_specs = (
        extra_map_specs
        if args.steer_maps is None
        else {n: s for n, s in extra_map_specs.items() if n in args.steer_maps}
    )
    swept_map_paths = {f"A_{n}": all_map_paths[f"A_{n}"] for n in swept_specs}
    try:
        check_files_exist(
            {**model_paths, **swept_map_paths},
            produced_by="run_train_cavs_affinemaps_resnet",
        )
    except FileNotFoundError as err:
        logger.warning(f"[{vision_model}] SKIPPED -- {err}")
        return pd.DataFrame()

    concept_vectors = build_concept_vectors(
        src_clf_path=model_paths["source_clf"],
        tgt_clf_path=model_paths["target_clf"],
        A_ortho_path=model_paths["A_ortho"],
        A_ls_path=model_paths["A_ls"],
        device=device,
        src_vmean_path=model_paths["source_vmean"],
        tgt_vmean_path=model_paths["target_vmean"],
        extra_map_paths={n: swept_map_paths[f"A_{n}"] for n in swept_specs},
    )
    v_T, b_T = concept_vectors["v_T"]
    concept_vectors["v_T_random"] = random_probe_like(
        v_T,
        b_T,
        seed=RANDOM_BASELINE_SEED + 1,  # same seed as the steering runs
    )
    keys = select_directions(concept_vectors, args)
    logger.info(f"[{vision_model}] {len(keys)} direction(s): {', '.join(keys)}")

    model, transform = load_resnet(tgt_model_name, device)
    alphas = np.arange(
        -args.alpha_max, args.alpha_max + 0.5 * args.alpha_step, args.alpha_step
    )

    frames = []
    for steer_class in args.steer_classes:
        _idx, wnid = TRUCK_CLASSES_WNID[steer_class]
        paths = list_class_image_paths(args.image_root / wnid)[: args.max_images]
        if not paths:
            logger.warning(
                f"[{vision_model}] no images for {steer_class} under {args.image_root / wnid}"
            )
            continue
        logger.info(
            f"[{vision_model}] {steer_class}: {len(paths)} images x {len(keys)} x {len(alphas)} alphas"
        )
        df = logit_delta_rows(
            model,
            transform,
            concept_vectors,
            keys,
            paths,
            cut_layer,
            alphas,
            device,
            batch_size=args.batch_size,
        )
        df.insert(0, "steer_class", steer_class)
        frames.append(df)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "cut_layer", args.cut_layer)
    out.insert(0, "target_model", tgt_model_name)
    out.insert(0, "source_model", src_model_name)
    out.insert(0, "vision_model", vision_model)
    return out


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mean / std / n of delta_logit per (pair, class, direction, alpha)."""
    group = ["vision_model", "source_model", "target_model", "cut_layer",
             "steer_class", "direction", "alpha"]  # fmt: skip
    return df.groupby(group, as_index=False).agg(
        logit_before=("logit_before", "mean"),
        logit_after=("logit_after", "mean"),
        delta_logit=("delta_logit", "mean"),
        delta_logit_std=("delta_logit", "std"),
        frac_pred_gtruck=(
            "pred_after",
            lambda p: float((p == GARBAGE_TRUCK_IDX).mean()),
        ),
        n_images=("image", "nunique"),
    )


def main(args: SteeringLogitDeltaParameters) -> None:
    if not args.image_root.is_dir():
        raise SystemExit(f"ImageNet val set not found: {args.image_root}")

    suffix = ("_normalized" if args.normalize_a else "") + probe_pool_suffix(
        args.probe_pool, args.clean_neg_frac
    )
    stem = f"steering_logit_delta_layer{args.cut_layer}{suffix}"
    logger.info(f"device: {DEVICE}")

    frames = []
    for vision_model in args.vision_model:
        df = run_vision_model(vision_model, args, DEVICE)
        if df.empty:
            continue
        # Written per model as the sweep goes, so a job that dies late keeps the rest.
        save_table(
            df,
            args.output_dir / f"{stem}_{vision_model}.csv",
            msg=f"{vision_model} (per image)",
        )
        save_table(
            summary_table(df),
            args.output_dir / f"{stem}_{vision_model}_summary.csv",
            msg=f"{vision_model} (mean per alpha)",
        )
        frames.append(df)

    if not frames:
        raise SystemExit("No vision model produced rows; nothing written.")
    combined = pd.concat(frames, ignore_index=True)
    save_table(combined, args.output_dir / f"{stem}.csv", msg="logit delta (per image)")
    save_table(
        summary_table(combined),
        args.output_dir / f"{stem}_summary.csv",
        msg="logit delta (mean per alpha)",
    )


if __name__ == "__main__":
    run_cli(main, SteeringLogitDeltaParameters)
