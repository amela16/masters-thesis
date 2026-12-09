from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger
from torchvision.datasets.folder import default_loader

from mthesis.models.vision_models.resnet import (
    GARBAGE_TRUCK_IDX,
    TRUCK_CLASSES_WNID,
    TRUCK_SUBSET_IDX,
    Transform,
    gtruck_rank_from_logits,
    run_stages,
    stages_after,
    stages_upto,
    subset_rank_from_logits,
)
from mthesis.preprocess.load_images import list_class_image_paths
from mthesis.utils.progress import track

STEER_BATCH_SIZE = 200

# Alpha window the subset CSV collapses over: positive alpha only (the sign
# that promotes garbage truck) and below the far tail where activations go
# off-manifold. Same convention as test/plot_steering_summary.py.
PEAK_ALPHA_MIN = 0.0
PEAK_ALPHA_MAX = 50.0

# Largest |alpha| of the default sweep grid (logspace(0, log10(150)) - 1).
DEFAULT_ALPHA_MAX = 149.0


# Source-space concept-vector keys. They live in the *source* activation space,
# so they are the ones that steer the source model directly (no A-map in
# between) -- the own-model counterpart of the transferred target sweep.
SOURCE_STEER_KEYS = ("v_S", "vmean_S", "v_S_random")


def _steer_keys(concept_vectors: dict) -> list[str]:
    """Target-space concept-vector keys (excludes the source-space v_S/vmean_S/v_S_random)."""
    exclude = set(SOURCE_STEER_KEYS)
    return [k for k in concept_vectors if k not in exclude]


@torch.no_grad()
def _model_steering_for_paths(
    concept_vectors: dict,
    tgt_model: torch.nn.Module,
    tgt_transform: Transform,
    image_paths: list[Path],
    cut_layer: str,
    n_alphas: int = 80,
    device: torch.device = torch.device("cuda"),
    keys: list[str] | None = None,
    alpha_max: float = DEFAULT_ALPHA_MAX,
) -> dict:
    """Alpha sweep -> per concept-vector fraction predicted garbage-truck + mean g-truck rank.

    Each quantity is computed twice: over all 1000 ImageNet classes, and
    restricted to ``TRUCK_SUBSET_IDX`` (garbage truck vs. its four confusable
    neighbours) -- the ``subset_*`` entries.

    ``keys`` selects the concept vectors to sweep; it defaults to the
    target-space ones. Pass ``SOURCE_STEER_KEYS`` (with the source model /
    transform) for the source-model sweep.

    ``alpha_max`` is the largest |alpha|: ``n_alphas`` log-spaced values per
    sign, from 0 to ``alpha_max``.
    """
    v = np.logspace(0, np.log10(alpha_max + 1), n_alphas) - 1
    alphas = np.r_[-v[:0:-1], v]
    keys = list(keys) if keys is not None else _steer_keys(concept_vectors)

    n = len(image_paths)
    hit_count = {k: np.zeros(len(alphas), dtype=np.float64) for k in keys}
    rank_sum = {k: np.zeros(len(alphas), dtype=np.float64) for k in keys}
    sub_hit_count = {k: np.zeros(len(alphas), dtype=np.float64) for k in keys}
    sub_rank_sum = {k: np.zeros(len(alphas), dtype=np.float64) for k in keys}
    part1, part2 = stages_upto(cut_layer), stages_after(cut_layer)

    for start in track(range(0, n, STEER_BATCH_SIZE), "Model steering batches"):
        chunk = image_paths[start : start + STEER_BATCH_SIZE]
        images = torch.stack([tgt_transform(default_loader(str(p))) for p in chunk]).to(
            device
        )
        feat = run_stages(tgt_model, images, part1)  # shared across keys

        for key in keys:
            vec = np.asarray(concept_vectors[key][0]).reshape(-1)
            vec = vec / (np.linalg.norm(vec) + 1e-8)
            v_t = torch.tensor(vec, dtype=torch.float32, device=device).view(
                1, -1, 1, 1
            )
            for a_idx, alpha in enumerate(alphas):
                logits = run_stages(tgt_model, feat + float(alpha) * v_t, part2)
                preds = logits.argmax(dim=1)
                # Number of garbage classified images
                hit_count[key][a_idx] += (preds == GARBAGE_TRUCK_IDX).sum().item()
                # Mean Rank of garbage truck prediction
                rank_sum[key][a_idx] += (
                    gtruck_rank_from_logits(logits, GARBAGE_TRUCK_IDX).sum().item()
                )
                # Same two quantities inside the truck-confusion subset: rank 1
                # there == garbage truck beats the four neighbour classes.
                sub_rank = subset_rank_from_logits(
                    logits, TRUCK_SUBSET_IDX, GARBAGE_TRUCK_IDX
                )
                sub_hit_count[key][a_idx] += (sub_rank == 1).sum().item()
                sub_rank_sum[key][a_idx] += sub_rank.sum().item()

    curves = {k: (hit_count[k] / n).tolist() for k in keys}
    gtruck_rank = {k: (rank_sum[k] / n).tolist() for k in keys}
    subset_curves = {k: (sub_hit_count[k] / n).tolist() for k in keys}
    subset_gtruck_rank = {k: (sub_rank_sum[k] / n).tolist() for k in keys}
    return {
        "alphas": alphas,
        "curves": curves,
        "gtruck_rank": gtruck_rank,
        "subset_curves": subset_curves,
        "subset_gtruck_rank": subset_gtruck_rank,
        "n_images": n,
    }


def compute_model_steering(
    concept_vectors: dict,
    tgt_model: torch.nn.Module,
    tgt_transform: Transform,
    steer_classes: dict[str, tuple[int, str]],
    imagenet_val_dir: Path,
    cut_layer: str,
    n_alphas: int = 80,
    device: torch.device = torch.device("cuda"),
    keys: list[str] | None = None,
    alpha_max: float = DEFAULT_ALPHA_MAX,
) -> dict[str, dict]:
    """{class_name: {alphas, curves, gtruck_rank}}, one entry per steer_classes class.

    Steer the target model on ImageNet val images along each unit-length
    concept direction, scaled by alpha, at the specified target layer.

    ``keys`` is forwarded to ``_model_steering_for_paths``: leave it unset for
    the target-space directions, or pass ``SOURCE_STEER_KEYS`` together with
    the source model/transform to sweep the source model instead.
    """
    results = {}
    for name, (_idx, wnid) in steer_classes.items():
        class_dir = imagenet_val_dir / wnid
        paths = list_class_image_paths(class_dir)
        if not paths:
            logger.warning(
                f"[model steering] no images for {name!r} ({wnid}) under {class_dir}; skipping"
            )
            continue
        logger.info(f"[model steering] {name}: {len(paths)} images from {class_dir}")
        results[name] = _model_steering_for_paths(
            concept_vectors,
            tgt_model,
            tgt_transform,
            paths,
            cut_layer,
            n_alphas,
            device,
            keys=keys,
            alpha_max=alpha_max,
        )
    return results


def compute_source_model_steering(
    concept_vectors: dict,
    src_model: torch.nn.Module,
    src_transform: Transform,
    steer_classes: dict[str, tuple[int, str]],
    imagenet_val_dir: Path,
    cut_layer: str,
    n_alphas: int = 80,
    device: torch.device = torch.device("cuda"),
    alpha_max: float = DEFAULT_ALPHA_MAX,
) -> dict[str, dict]:
    """Same sweep as ``compute_model_steering``, run on the *source* model.

    Uses the source-space directions (``SOURCE_STEER_KEYS``) added at the
    source cut layer, so no A-map is involved: this is the own-model
    reference the transferred target curves are compared against.
    """
    keys = [k for k in SOURCE_STEER_KEYS if k in concept_vectors]
    missing = [k for k in SOURCE_STEER_KEYS if k not in concept_vectors]
    if missing:
        logger.warning(
            f"[source steering] concept vectors not available, skipping: {missing}"
        )
    if not keys:
        return {}
    return compute_model_steering(
        concept_vectors=concept_vectors,
        tgt_model=src_model,
        tgt_transform=src_transform,
        steer_classes=steer_classes,
        imagenet_val_dir=imagenet_val_dir,
        cut_layer=cut_layer,
        n_alphas=n_alphas,
        device=device,
        keys=keys,
        alpha_max=alpha_max,
    )


def save_steering_npz(result: dict, path: Path) -> None:
    payload = {"alphas": np.asarray(result["alphas"])}
    payload.update({f"curve__{k}": np.asarray(v) for k, v in result["curves"].items()})
    payload.update(
        {f"rank__{k}": np.asarray(v) for k, v in result["gtruck_rank"].items()}
    )
    payload.update(
        {
            f"subset_curve__{k}": np.asarray(v)
            for k, v in result.get("subset_curves", {}).items()
        }
    )
    payload.update(
        {
            f"subset_rank__{k}": np.asarray(v)
            for k, v in result.get("subset_gtruck_rank", {}).items()
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)  # type: ignore
    logger.info(f"Saved {path}")


def load_steering_npz(path: Path, n_images: float = np.nan) -> dict:
    """Inverse of :func:`save_steering_npz`, as a ``compute_model_steering`` result.

    Lets the collapsed tables be rebuilt from an already-written sweep --
    ``steering_long_table(load_steering_npz(p))`` -- without re-running the
    forward passes. ``n_images`` is not part of the payload, so it is passed
    in (the tables carry it as a column).
    """
    z = np.load(path, allow_pickle=True)
    slots = {
        "curve__": "curves",
        "rank__": "gtruck_rank",
        "subset_curve__": "subset_curves",
        "subset_rank__": "subset_gtruck_rank",
    }
    result: dict = {"alphas": np.asarray(z["alphas"]), "n_images": n_images}
    result.update({name: {} for name in slots.values()})
    for key in z.files:
        for prefix, name in slots.items():
            if key.startswith(prefix):
                result[name][key[len(prefix) :]] = np.asarray(z[key])
                break
    return result


# ---------------------------------------------------------------------------
# Collapsed subset table
# ---------------------------------------------------------------------------


def subset_summary_table(results: dict[str, dict]) -> pd.DataFrame:
    """Collapse every sweep to the truck-subset scalars, one row per (class, direction).

    For each steer class and concept direction: the unsteered (alpha ~ 0)
    values, the peak restricted garbage-truck fraction and the minimum mean
    restricted rank over ``PEAK_ALPHA_MIN < alpha <= PEAK_ALPHA_MAX``, and the
    alphas where those occur. The 1000-class fraction/rank at the same alphas
    ride along so the restricted and unrestricted views sit side by side.
    """
    subset_names = list(TRUCK_CLASSES_WNID)
    rows = []
    for steer_class, res in results.items():
        alphas = np.asarray(res["alphas"], dtype=np.float64)
        win = (alphas > PEAK_ALPHA_MIN) & (alphas <= PEAK_ALPHA_MAX)
        a0 = int(np.argmin(np.abs(alphas)))
        if not win.any():
            continue
        win_idx = np.flatnonzero(win)

        for key, sub_curve in res["subset_curves"].items():
            sub_curve = np.asarray(sub_curve, dtype=np.float64)
            sub_rank = np.asarray(res["subset_gtruck_rank"][key], dtype=np.float64)
            curve = np.asarray(res["curves"][key], dtype=np.float64)
            rank = np.asarray(res["gtruck_rank"][key], dtype=np.float64)

            i_frac = int(win_idx[np.argmax(sub_curve[win])])
            i_rank = int(win_idx[np.argmin(sub_rank[win])])
            rows.append(
                {
                    "steer_class": steer_class,
                    "direction": key,
                    "n_images": res.get("n_images", np.nan),
                    "subset_classes": "|".join(subset_names),
                    "base_frac_subset": sub_curve[a0],
                    "peak_frac_subset": sub_curve[i_frac],
                    "peak_frac_alpha": alphas[i_frac],
                    "base_rank_subset": sub_rank[a0],
                    "min_rank_subset": sub_rank[i_rank],
                    "min_rank_alpha": alphas[i_rank],
                    # 1000-class counterparts, for reference.
                    "base_frac_full": curve[a0],
                    "peak_frac_full": float(curve[win].max()),
                    "base_rank_full": rank[a0],
                    "min_rank_full": float(rank[win].min()),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Full alpha sweep as a long table
# ---------------------------------------------------------------------------


def steering_long_table(results: dict[str, dict]) -> pd.DataFrame:
    """The uncollapsed sweeps as one long table: a row per (class, direction, alpha).

    Columns: the fraction of the steer class' images predicted garbage truck
    and the mean garbage-truck rank over all 1000 ImageNet classes
    (``frac_full`` / ``rank_full``), plus the same two quantities in the
    restricted five-class label space of ``TRUCK_CLASSES_WNID``
    (``frac_subset`` / ``rank_subset``) -- there ``frac_subset`` is the
    fraction whose restricted argmax is garbage truck, i.e. the ``rank_subset
    == 1`` share.
    """
    rows = []
    for steer_class, res in results.items():
        alphas = np.asarray(res["alphas"], dtype=np.float64)
        for key, curve in res["curves"].items():
            rows.append(
                pd.DataFrame(
                    {
                        "steer_class": steer_class,
                        "direction": key,
                        "n_images": res.get("n_images", np.nan),
                        "alpha": alphas,
                        "frac_full": np.asarray(curve, dtype=np.float64),
                        "rank_full": np.asarray(
                            res["gtruck_rank"][key], dtype=np.float64
                        ),
                        "frac_subset": np.asarray(
                            res["subset_curves"][key], dtype=np.float64
                        ),
                        "rank_subset": np.asarray(
                            res["subset_gtruck_rank"][key], dtype=np.float64
                        ),
                    }
                )
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "steer_class",
                "direction",
                "n_images",
                "alpha",
                "frac_full",
                "rank_full",
                "frac_subset",
                "rank_subset",
            ]
        )
    return pd.concat(rows, ignore_index=True)
