r"""Cosine similarity between the layer-4 concept vectors and the garbage-truck
row of the TARGET model's classifier.

Activation \sigma_4(x) is a Tensor of shape 512 x 7 x 7.

The ResNet head after the last layer4 ReLU is

    f(x) = W * GAP(sigma_4(x)) + b,    W in R^{1000 x C}  (C = 512 / 2048)

and the layer-4 probes live in the same C-dim per-position space as the input
of W, so cos(v, W[569]) says how much a concept direction points towards the
garbage-truck logit (569 = n03417042 "garbage truck, dustcart").

Concept vectors (all in the target model's layer-4 space):
    v_T, vmean_T,
    v_fwd_<map>, vmean_fwd_<map>, v_geo_<map>, vmean_geo_<map>
        for <map> in ortho, ls, cond1, cond5, cond10, cond30, random
    v_T_random

Besides the signed cosine to row 569, each row records where 569 ranks among
all 1000 classes by that cosine (1 = the class the vector is most aligned with)
and which class is the most aligned one, so a small cosine can be read against
what the vector does point at. ``subset_rank`` repeats the rank among the five
truck classes only (TRUCK_SUBSET_IDX).

A second table compares the SOURCE-native vectors v_S, vmean_S with the
source model's own fc.weight row 569 (same columns), as a reference for how
aligned the concept is before any transfer.
"""

from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import timm
import torch
from loguru import logger

from mthesis.models.vision_models.resnet import (
    GARBAGE_TRUCK_IDX,
    TRUCK_SUBSET_IDX,
    load_vision_model_config,
)
from mthesis.run.common.cli import run_cli
from mthesis.run.common.parameters import ProbeSubtreeParameters, UnitFloat
from mthesis.run.config import (
    RANDOM_BASELINE_SEED,
    check_files_exist,
    extra_map_files,
    load_extra_map_specs,
    model_files,
    probe_pool_suffix,
)
from mthesis.run.resnet.run_negative_steering import (
    DEFAULT_VISION_MODELS,
    resolve_output_dir,
    resolve_params,
)
from mthesis.transfer.concept_vectors import build_concept_vectors, random_probe_like
from mthesis.utils.paths import get_git_root
from mthesis.utils.save import save_table
from mthesis.utils.tables import table_text

# W only exists for the pooled layer4 output, so only layer-4 probes match it.
CUT_LAYER: Literal[4] = 4
BASE_MAPS = ("ortho", "ls")  # always fitted by run_train_cavs_affinemaps_resnet
DEFAULT_MAPS = ["ortho", "ls", "cond1", "cond5", "cond10", "cond30", "random"]
DEFAULT_CLEAN_NEG_FRAC = 1.0  # the layer-4 runs were fitted with CLEAN_NEG_FRAC=1.0

COMBINED_DIR = get_git_root() / "ckpts" / "resnet" / "fc_cosine"
PER_PAIR_CSV = "fc_cosine_garbage_truck.csv"
PER_PAIR_SOURCE_CSV = "fc_cosine_garbage_truck_source.csv"
SOURCE_KEYS = ["v_S", "vmean_S"]  # compared against the SOURCE model's fc


class FcCosineParameters(ProbeSubtreeParameters):
    cut_layer: Literal[4] = CUT_LAYER
    """Fixed: the classifier weight W only exists for the pooled layer4 output."""
    clean_neg_frac: UnitFloat = DEFAULT_CLEAN_NEG_FRAC
    """Clean-negative share of the probe pool (default: the '_cleanneg1' layer-4 runs)."""
    vision_model: list[str] = DEFAULT_VISION_MODELS
    """params/resnet/vision_model/<name>.yaml names (default: all 18 a1/a3/tv pairs of ResNet-18/34/50)."""
    maps: list[str] = DEFAULT_MAPS
    """Map names whose transferred vectors are compared."""
    output_dir: Path = COMBINED_DIR
    """Where the combined CSVs go."""


# ---------------------------------------------------------------------------
# Cosine table
# ---------------------------------------------------------------------------
def ordered_keys(concept_vectors: dict, maps: list[str]) -> list[str]:
    """v_T, vmean_T, then the four transferred vectors per map, then random."""
    keys = ["v_T", "vmean_T"]
    for name in maps:
        keys += [
            f"v_fwd_{name}",
            f"vmean_fwd_{name}",
            f"v_geo_{name}",
            f"vmean_geo_{name}",
        ]
    keys.append("v_T_random")
    return [k for k in keys if k in concept_vectors]


def fc_cosine_rows(
    concept_vectors: dict,
    keys: list[str],
    fc_weight: np.ndarray,
    class_idx: int = GARBAGE_TRUCK_IDX,
    subset_idx: list[int] = TRUCK_SUBSET_IDX,
) -> pd.DataFrame:
    """One row per concept vector: cos(v, W[class_idx]) plus its class rank.

    ``subset_rank`` is the same rank restricted to the truck classes
    ``subset_idx`` (1 = garbage truck is the most aligned truck class).
    """
    if class_idx not in subset_idx:
        raise ValueError(f"class {class_idx} not in subset {subset_idx}")
    W = np.asarray(fc_weight, dtype=np.float64)  # (1000, C)
    # direction is independent of its margnitude, every row length 1
    W_unit = W / np.linalg.norm(W, axis=1, keepdims=True)

    rows = []
    # for every concept vector
    for key in keys:
        # concept vector unit length
        v = np.asarray(concept_vectors[key][0], dtype=np.float64).reshape(-1)
        if v.shape[0] != W.shape[1]:
            raise ValueError(
                f"{key} has dim {v.shape[0]} but fc expects {W.shape[1]} -- "
                "were these probes fitted at a cut layer other than 4?"
            )
        v_unit = v / float(np.linalg.norm(v))
        # cosine sim with every ImageNet class
        cos_all = W_unit @ v_unit  # (1000,)
        # cosine sim with garbage-truck value
        cos = float(cos_all[class_idx])
        # cosine sim with the truck classes only
        cos_subset = cos_all[subset_idx]
        rows.append(
            {
                "concept_vector": key,
                "class_idx": class_idx,
                "cos_sim": cos,
                "class_rank": int((cos_all > cos).sum()) + 1,
                "farther_from_90_rank": int((np.abs(cos_all) > abs(cos)).sum()) + 1,
                "most_aligned_class": int(cos_all.argmax()),
                "most_aligned_cos": float(cos_all.max()),
                "subset_rank": int((cos_subset > cos).sum()) + 1,
                "subset_farther_from_90_rank": int(
                    (np.abs(cos_subset) > abs(cos)).sum()
                )
                + 1,
                "subset_most_aligned_class": int(subset_idx[int(cos_subset.argmax())]),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# One model pair
# ---------------------------------------------------------------------------
@cache
def load_fc_weight(model_name: str) -> np.ndarray:
    model = timm.create_model(model_name, pretrained=True).eval()
    return model.fc.weight.detach().cpu().numpy()  # type:ignore


def _add_pair_columns(
    df: pd.DataFrame,
    vision_model: str,
    src_model_name: str,
    tgt_model_name: str,
    fc_model: str,
) -> None:
    df.insert(0, "fc_model", fc_model)
    df.insert(0, "cut_layer", CUT_LAYER)
    df.insert(0, "target_model", tgt_model_name)
    df.insert(0, "source_model", src_model_name)
    df.insert(0, "vision_model", vision_model)


def run_vision_model(
    vision_model: str, args: FcCosineParameters
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cosine tables for one ``params/resnet/vision_model/<name>.yaml`` pair.

    Returns (target table, source table): the target-space vectors against
    the target fc, and v_S / vmean_S against the source fc. Both are empty
    (after printing why) when the pair's layer-4 probes or ls/ortho maps are
    missing. A missing cond/random map only drops that map's vectors.
    """
    # read source and target model names from configuraiton
    cfg = load_vision_model_config(vision_model)
    src_model_name = cfg["source"]["model_name"]
    tgt_model_name = cfg["target"]["model_name"]
    logger.info(f"=== {vision_model}: {src_model_name} -> {tgt_model_name} ===")

    output_dir = resolve_output_dir(src_model_name, tgt_model_name, args)
    model_paths = model_files(output_dir)
    try:
        check_files_exist(model_paths, produced_by="run_train_cavs_affinemaps_resnet")
    except FileNotFoundError as err:
        logger.warning(f"[{vision_model}] SKIPPED -- {err}")
        return pd.DataFrame(), pd.DataFrame()

    # precomputed probe/ mapping files
    params_path = resolve_params(vision_model, args)
    specs = load_extra_map_specs(params_path)
    all_map_paths = extra_map_files(output_dir, specs)
    extra_map_paths, maps = {}, []
    for name in args.maps:
        if name in BASE_MAPS:
            maps.append(name)
        elif name not in specs:
            logger.warning(
                f"[{vision_model}] map {name!r} not in {params_path}; dropped"
            )
        elif not all_map_paths[f"A_{name}"].exists():
            logger.warning(
                f"[{vision_model}] map {name!r} missing: {all_map_paths[f'A_{name}']}; dropped"
            )
        else:
            extra_map_paths[name] = all_map_paths[f"A_{name}"]
            maps.append(name)

    # construct concept vectors
    concept_vectors = build_concept_vectors(
        src_clf_path=model_paths["source_clf"],
        tgt_clf_path=model_paths["target_clf"],
        A_ortho_path=model_paths["A_ortho"],
        A_ls_path=model_paths["A_ls"],
        device=torch.device("cpu"),
        src_vmean_path=model_paths["source_vmean"],
        tgt_vmean_path=model_paths["target_vmean"],
        extra_map_paths=extra_map_paths,
    )
    v_T, b_T = concept_vectors["v_T"]
    concept_vectors["v_T_random"] = random_probe_like(
        v_T,
        b_T,
        seed=RANDOM_BASELINE_SEED + 1,  # same seed as the steering runs
    )

    # Load W
    fc_weight = load_fc_weight(tgt_model_name)

    # Compute cos(v, W_569)
    df = fc_cosine_rows(concept_vectors, ordered_keys(concept_vectors, maps), fc_weight)
    _add_pair_columns(df, vision_model, src_model_name, tgt_model_name, tgt_model_name)
    save_table(df, output_dir / PER_PAIR_CSV, msg=f"{vision_model} fc cosine")
    logger.info(
        table_text(
            df[["concept_vector", "cos_sim", "class_rank"]], f"{vision_model} fc cosine"
        )
    )

    # Source-native vectors against the source model's own classifier
    src_df = fc_cosine_rows(
        concept_vectors, SOURCE_KEYS, load_fc_weight(src_model_name)
    )
    _add_pair_columns(
        src_df, vision_model, src_model_name, tgt_model_name, src_model_name
    )
    save_table(
        src_df, output_dir / PER_PAIR_SOURCE_CSV, msg=f"{vision_model} source fc cosine"
    )
    logger.info(
        table_text(
            src_df[["concept_vector", "cos_sim", "class_rank"]],
            f"{vision_model} source fc cosine",
        )
    )
    return df, src_df


def main(args: FcCosineParameters) -> None:
    frames, src_frames, skipped = [], [], []
    for vision_model in args.vision_model:
        df, src_df = run_vision_model(vision_model, args)
        if df.empty:
            skipped.append(vision_model)
        else:
            frames.append(df)
            src_frames.append(src_df)

    if not frames:
        raise SystemExit("No vision model produced rows; nothing written.")

    suffix = ("_normalized" if args.normalize_a else "") + probe_pool_suffix(
        args.probe_pool, args.clean_neg_frac
    )
    combined = pd.concat(frames, ignore_index=True)
    save_table(
        combined,
        args.output_dir / f"fc_cosine_garbage_truck_layer{CUT_LAYER}{suffix}.csv",
        msg="fc cosine (all pairs)",
    )
    save_table(
        pd.concat(src_frames, ignore_index=True),
        args.output_dir
        / f"fc_cosine_garbage_truck_source_layer{CUT_LAYER}{suffix}.csv",
        msg="source fc cosine (all pairs)",
    )
    if skipped:
        logger.warning(f"Skipped (missing layer-4 checkpoints): {', '.join(skipped)}")


if __name__ == "__main__":
    run_cli(main, FcCosineParameters)
