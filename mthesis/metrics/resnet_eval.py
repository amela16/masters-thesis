from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from mthesis.config import Params
from mthesis.models.vision_models.resnet import (
    CUT_LAYER_BY_IDX,
    GARBAGE_TRUCK_IDX,
    TOW_TRUCK_IDX,
    gtruck_rank_from_logits,
    run_stages,
    stages_after,
    stages_upto,
)
from mthesis.preprocess.compute_activations import (
    binary_loader,
    precompute,
    sample_token_probe_set,
    token_probe_splits,
)

# Canonical steerable target-space concept vectors (v_S / vmean_S excluded).
STEER_KEYS = [
    "v_T",
    "vmean_T",
    "v_fwd_ortho",
    "v_geo_ortho",
    "vmean_fwd_ortho",
    "vmean_geo_ortho",
    "v_fwd_ls",
    "v_geo_ls",
    "vmean_fwd_ls",
    "vmean_geo_ls",
    "v_fwd_specfloor",
    "v_geo_specfloor",
    "vmean_fwd_specfloor",
    "vmean_geo_specfloor",
]


def steer_keys(concept_vectors: dict[str, tuple[np.ndarray, np.ndarray]]) -> list[str]:
    """Remove v_S and vmean_S from concept vectors"""
    keys = [k for k in STEER_KEYS if k in concept_vectors]
    keys += sorted(
        k for k in concept_vectors if k not in keys and k not in ("v_S", "vmean_S")
    )
    return keys


# ``{v,vmean}_{fwd,geo}_<map name>`` -- every transferred vector carries the
# name of the map it came through; the base keys (v_T / vmean_T / v_T_random)
# do not and so never match.
_MAP_SUFFIX_RE = re.compile(r"^(?:v|vmean)_(?:fwd|geo)_(.+)$")


def filter_steer_keys(keys: list[str], maps: list[str] | None) -> list[str]:
    """Keep only the transferred vectors of ``maps`` (``None`` -> keep everything).

    The alpha sweep costs one forward pass per (key, alpha, image), so it is
    the stage that a long ``extra_maps`` list -- a cond_target sweep -- makes
    expensive. Restricting it lets the sweep answer the detection question
    (ROC-AUC of the pullback vs cond(A), which is where cond_target actually
    moves anything) without paying for causal sweeps along maps that only
    differ in conditioning. Base keys are always kept: they are the
    target-native ceiling and the random control every panel is read against.
    """
    if maps is None:
        return list(keys)
    allowed = set(maps)
    return [
        k
        for k in keys
        if (m := _MAP_SUFFIX_RE.match(k)) is None or m.group(1) in allowed
    ]


# ---------------------------------------------------------------------------
# Steering
# ---------------------------------------------------------------------------


def resnet_clf_steering(
    params: Params,
    paths: dict[str, Path],
    concept_vectors: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict:
    """Probe steering on the tow-truck target tokens (entanglement probe)."""
    from mthesis.metrics.steering.probe_steering import compute_probe_steering

    device = params.device
    bundle = precompute(params, device)

    if bundle.tok_tow_tgt is not None:
        # All clean tow-truck tokens (the probes are token-level).
        acts = bundle.tok_tow_tgt.reshape(-1, bundle.tok_tow_tgt.shape[-1])
        labels = np.zeros(len(acts), dtype=np.int64)
    else:
        # No tow-truck images: fall back to run 0's garbage-truck token test split.
        # clean_frac defaults to 0, so every row comes from the watermarked
        # tokens already held in the bundle and from_clean is all-False.
        img_of_tok, tok_of_tok, y_tok, _ = sample_token_probe_set(
            bundle.wm_mask_pos,
            bundle.wm_mask_neg,
            seed=int(params.src_clf_data_seeds[0]),
        )
        test_idx = token_probe_splits(
            img_of_tok,
            n_images=bundle.tok_probe_tgt.shape[0],
            seed=int(params.src_model_data_seeds[0]),
        )[2]
        sel = torch.from_numpy(test_idx)
        acts = bundle.tok_probe_tgt[
            torch.from_numpy(img_of_tok)[sel], torch.from_numpy(tok_of_tok)[sel]
        ]
        labels = y_tok[test_idx]

    loaders = {"test": binary_loader(acts, labels, device)}
    return compute_probe_steering(
        concept_vectors=concept_vectors,
        tgt_acts_loaders_binarylabels=loaders,
        tgt_clf_path=paths["tgt_clf"],
        device=device,
    )


@torch.no_grad()
def resnet_model_steering(
    params: Params,
    paths: dict[str, Path],
    concept_vectors: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict:
    """Inject ``alpha * v`` at the cut layer of the target ResNet on tow-truck imgs.

    Returns ``{"alphas", "curves", "tow_acc", "gtruck_rank"}`` where ``curves``
    is the fraction driven to garbage truck per concept vector (the quantity the
    overview's ``model_steering.npz`` plots).
    """
    from torchvision.datasets.folder import default_loader

    device = params.device
    bundle = precompute(params, device)
    cut_layer = CUT_LAYER_BY_IDX[params.src_layer_idx]

    v = np.logspace(0, np.log10(150), 80) - 1
    alphas = np.r_[-v[:0:-1], v]

    if not bundle.steer_paths:
        logger.warning("[resnet] no tow-truck steering images; model steering empty")
        return {"alphas": alphas, "curves": {}, "tow_acc": {}, "gtruck_rank": {}}

    images = torch.stack(
        [bundle.tgt_transform(default_loader(str(p))) for p in bundle.steer_paths]
    ).to(device)
    part1, part2 = stages_upto(cut_layer), stages_after(cut_layer)
    feat = run_stages(bundle.tgt_model, images, part1)  # shared across keys

    keys = steer_keys(concept_vectors)
    curves: dict[str, list] = {k: [] for k in keys}
    tow_acc: dict[str, list] = {k: [] for k in keys}
    gtruck_rank: dict[str, list] = {k: [] for k in keys}
    for key in keys:
        vec = np.asarray(concept_vectors[key][0]).reshape(-1)
        vec = vec / (np.linalg.norm(vec) + 1e-8)
        v_t = torch.tensor(vec, dtype=torch.float32, device=device).view(1, -1, 1, 1)
        for alpha in alphas:
            logits = run_stages(bundle.tgt_model, feat + float(alpha) * v_t, part2)
            preds = logits.argmax(dim=1)
            curves[key].append((preds == GARBAGE_TRUCK_IDX).float().mean().item())
            tow_acc[key].append((preds == TOW_TRUCK_IDX).float().mean().item())
            gtruck_rank[key].append(
                gtruck_rank_from_logits(logits, GARBAGE_TRUCK_IDX).float().mean().item()
            )
    return {
        "alphas": alphas,
        "curves": curves,
        "tow_acc": tow_acc,
        "gtruck_rank": gtruck_rank,
    }
