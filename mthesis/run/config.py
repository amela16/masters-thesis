import hashlib
import json
from pathlib import Path
from typing import Literal, get_args

import h5py
import numpy as np
from loguru import logger

from mthesis.config import Split
from mthesis.models.affine_mappings.specs import (
    ExtraMapSpecs,
    dump_extra_maps,
    parse_extra_maps,
)
from mthesis.models.vision_models.resnet import preprocessing_suffix
from mthesis.utils.paths import get_git_root

ACTIVATIONS_ROOT_RESNET = Path("/temp")
CV_SPLIT_SEED = 0
RANDOM_BASELINE_SEED = 0


def activations_dir(
    activation_root: Path, src_model: str, tgt_model: str, src_idx: int, tgt_idx: int
) -> Path:
    """ACTIVATIONS_ROOT_RESNET = Path("/temp")"""
    return (
        activation_root
        / f"resnet_activations_{src_model}_{tgt_model}_src{src_idx}_tgt{tgt_idx}"
        f"{preprocessing_suffix()}"
    )


def split_assignment(
    n: int, seed: int, frac_train: float = 0.6, frac_val: float = 0.2
) -> np.ndarray:
    """Seeded image-level train(0)/val(1)/test(2) assignment, one entry per image.

    Shared by activation generation (which fits probes on fold 0/1) and the
    explanation stage (which reconstructs fold 2, the held-out images, from
    the seed alone).
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_tr = int(round(frac_train * n))
    n_va = int(round(frac_val * n))
    split = np.empty(n, dtype=np.int64)
    split[perm[:n_tr]] = 0
    split[perm[n_tr : n_tr + n_va]] = 1
    split[perm[n_tr + n_va :]] = 2
    return split


# How a probe set's two classes are built. "coverage" is the token-level
# concept (covered vs uncovered tokens, with clean_neg_frac of the negatives
# taken from the clean image); "image" is the image-level concept (random
# tokens of the stamped image vs random tokens of the clean image).
ProbePool = Literal["coverage", "image"]
PROBE_POOLS: tuple[ProbePool, ...] = get_args(ProbePool)


def probe_pool_suffix(
    probe_pool: ProbePool = "coverage", clean_neg_frac: float = 0.0
) -> str:
    """Path suffix naming how a probe set's two classes were built.

    Every pool is named, the default included, so a path always says which
    probe produced it:

    ==========================  ===============
    pool                        suffix
    ==========================  ===============
    coverage, clean_neg_frac 0  ``_coverage``
    coverage, clean_neg_frac f  ``_cleanneg<f>``
    image                       ``_image``
    ==========================  ===============

    Note this means the default no longer maps to an unsuffixed path: artifacts
    written before the suffix was introduced live under the bare
    ``<src>_<tgt>_<s>_<t>`` name and must be renamed to ``..._coverage`` to be
    found again.
    """
    if probe_pool not in PROBE_POOLS:
        raise ValueError(
            f"probe_pool must be one of {PROBE_POOLS}, got {probe_pool!r}."
        )
    if not 0.0 <= clean_neg_frac <= 1.0:
        raise ValueError(f"clean_neg_frac must be in [0, 1], got {clean_neg_frac}.")
    if probe_pool == "image":
        # clean_neg_frac is a coverage-mode knob and does not apply here.
        return "_image"
    return "_coverage" if clean_neg_frac == 0.0 else f"_cleanneg{clean_neg_frac:g}"


# Which ImageNet classes the probe's training (cv) and held-out eval (val)
# images come from. "garbage_truck": the hand-filtered garbage-truck images and
# the garbage-truck val folder; "trucks": those plus every other class of
# TRUCK_CLASSES_WNID.
CvClasses = Literal["garbage_truck", "trucks"]


def cv_classes_suffix(cv_classes: CvClasses = "garbage_truck") -> str:
    """Path tag of the probe's training classes; untagged for garbage truck so existing runs keep their paths."""
    return "" if cv_classes == "garbage_truck" else f"_{cv_classes}"


def probe_pool_dir(
    probe_pool: ProbePool = "coverage", clean_neg_frac: float = 0.0
) -> str:
    """Folder under ``ckpts/resnet/`` grouping every run of one probe pool.

    The pool tag without its leading underscore -- ``coverage`` /
    ``cleanneg<f>`` / ``image`` -- so all runs of one pool sit together, e.g.
    ``ckpts/resnet/cleanneg1/<src>_<tgt>_4_4_cleanneg1``.
    """
    return probe_pool_suffix(probe_pool, clean_neg_frac).removeprefix("_")


def activation_files(
    activation_root: Path,
    src_model: str,
    tgt_model: str,
    src_idx: int,
    tgt_idx: int,
    clean_neg_frac: float = 0.0,
    probe_pool: ProbePool = "coverage",
    eval_clean_neg_frac: float | None = None,
    eval_probe_pool: ProbePool | None = None,
    cv_classes: CvClasses = "garbage_truck",
) -> dict[str, Path]:
    """Stage 1's .h5 outputs for one model pair, keyed the way later stages expect.

    The **cv** files carry the probe's TRAINING pool and are keyed by
    ``(probe_pool, clean_neg_frac)``. The **val** files are the held-out
    ImageNet-val eval set and are keyed independently by
    ``(eval_probe_pool, eval_clean_neg_frac)``, which default to the training
    pool. Keeping them separate is what lets several probe variants be scored on
    one shared eval file: ROC-AUC is only comparable across probes when the
    negative pool it is measured against is identical, since an easier negative
    pool raises AUC on its own.

    A non-default ``cv_classes`` tags the cv and val files alike, so such a run
    never writes a file a garbage-truck run reads.

    The A files hold clean multi-class ImageNet tokens with no probe labels at
    all, so they stay shared across every pool and the expensive ImageNet
    extraction is never repeated.
    """
    d = activations_dir(
        activation_root=activation_root,
        src_model=src_model,
        tgt_model=tgt_model,
        src_idx=src_idx,
        tgt_idx=tgt_idx,
    )
    cv_sfx = cv_classes_suffix(cv_classes)
    sfx = probe_pool_suffix(probe_pool, clean_neg_frac) + cv_sfx
    eval_sfx = (
        probe_pool_suffix(
            probe_pool if eval_probe_pool is None else eval_probe_pool,
            clean_neg_frac if eval_clean_neg_frac is None else eval_clean_neg_frac,
        )
        + cv_sfx
    )
    return {
        "source_cv": d / f"source_cv_idx{src_idx}{sfx}.h5",
        "target_cv": d / f"target_cv_idx{tgt_idx}{sfx}.h5",
        "source_val": d / f"source_val_idx{src_idx}{eval_sfx}.h5",
        "target_val": d / f"target_val_idx{tgt_idx}{eval_sfx}.h5",
        "source_A": d / f"source_A_idx{src_idx}.h5",
        "target_A": d / f"target_A_idx{tgt_idx}.h5",
    }


def load_h5_split(h5_path: Path, layer_idx: int, split: Split) -> np.ndarray:
    """One split's activations at ``layer_idx`` from an activation .h5 file."""
    with h5py.File(h5_path, "r") as f:
        return np.array(f[split][f"layer_{layer_idx}"])  # type: ignore


def model_files(output_dir: Path) -> dict[str, Path]:
    """Stage 2's fixed probe/affine-map outputs (ls/ortho + probes) inside one ckpts_output_dir.

    Configured extra maps (specfloor/cond/random/...) are not fixed slots --
    see ``extra_map_files``.
    """
    return {
        "source_clf": output_dir / "source_clf.joblib",
        "target_clf": output_dir / "target_clf.joblib",
        "source_vmean": output_dir / "source_vmean.npz",
        "target_vmean": output_dir / "target_vmean.npz",
        "A_ls": output_dir / "A_ls.npz",
        "A_ortho": output_dir / "A_ortho.npz",
        "A_random": output_dir / "extra_maps_3cf49b46/A_random.npz",
    }


def load_extra_map_specs(params_path: Path) -> ExtraMapSpecs:
    """Load + validate the ``extra_maps`` block of a resnet params JSON."""
    with Path(params_path).open() as f:
        cfg = json.load(f)
    return parse_extra_maps(cfg.get("extra_maps"))


def extra_maps_signature(specs: ExtraMapSpecs) -> str:
    """Short deterministic hash of a validated ``extra_maps`` spec.

    Two ``--params`` files with the same ``extra_maps`` content (regardless
    of key order or which file they live in) hash to the same value; any
    change to the specfloor/cond/random hyperparameters hashes to a
    different one. Used to key :func:`extra_maps_dir` so that fitting extra
    maps with a different params file never silently overwrites another
    run's ``A_specfloor.npz`` / ``A_cond.npz`` / ... in the same directory.
    """
    canonical = json.dumps(dump_extra_maps(specs), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:8]


def extra_maps_dir(output_dir: Path, specs: ExtraMapSpecs) -> Path:
    """Subdirectory of ``output_dir`` holding one ``extra_maps`` spec's fitted maps.

    ``output_dir`` (:func:`ckpts_output_dir`) is shared by every ``--params``
    file for one model pair, since the CV probes and A_ls/A_ortho it also
    holds do not depend on ``extra_maps`` at all. Only the configured extra
    maps vary with ``--params``, so only they need a spec-keyed subdirectory.
    """
    return output_dir / f"extra_maps_{extra_maps_signature(specs)}"


def extra_map_files(output_dir: Path, specs: ExtraMapSpecs) -> dict[str, Path]:
    """{name: path} for every configured extra map, keyed like ``model_files``' A_* entries."""
    d = extra_maps_dir(output_dir, specs)
    return {f"A_{name}": d / f"A_{name}.npz" for name in specs}


def write_extra_maps_config(
    output_dir: Path,
    specs: ExtraMapSpecs,
    params_path: Path,
    vision_model: str,
    src_model: str,
    tgt_model: str,
    src_idx: int,
    tgt_idx: int,
    clean_neg_frac: float = 0.0,
    probe_pool: ProbePool = "coverage",
    eval_clean_neg_frac: float | None = None,
    eval_probe_pool: ProbePool | None = None,
    cv_classes: CvClasses = "garbage_truck",
) -> Path:
    """Write a resolved-config audit file next to one spec's fitted extra maps.

    Mirrors ``mthesis.utils.params_io.save_run_config`` on the MLP side: nothing
    else on disk records which ``--params`` file / vision-model variant
    produced a given ``extra_maps_<hash>`` directory, since
    :func:`ckpts_output_dir` only keys on the model pair and cut layers.
    """
    d = extra_maps_dir(output_dir, specs)
    d.mkdir(parents=True, exist_ok=True)
    data = {
        "params_path": str(params_path),
        "vision_model": vision_model,
        "source_model": src_model,
        "target_model": tgt_model,
        "cut_layer_src": src_idx,
        "cut_layer_tgt": tgt_idx,
        "cv_split_seed": CV_SPLIT_SEED,
        "probe_pool": probe_pool,
        "clean_neg_frac": clean_neg_frac,
        "eval_probe_pool": eval_probe_pool,
        "eval_clean_neg_frac": eval_clean_neg_frac,
        "cv_classes": cv_classes,
        "random_baseline_seed": RANDOM_BASELINE_SEED,
        "extra_maps": dump_extra_maps(specs),
    }
    config_path = d / "extra_maps_config.json"
    with config_path.open("w") as f:
        json.dump(data, f, indent=4)
    logger.info(f"Saved config to: {config_path}")
    return config_path


def check_files_exist(paths: dict[str, Path], produced_by: str) -> None:
    """Fail fast if a previous stage's outputs are missing."""
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing file(s); run {produced_by} first:\n  " + "\n  ".join(missing)
        )


def ckpts_output_dir(
    src_model: str,
    tgt_model: str,
    src_idx: int,
    tgt_idx: int,
    normalized: bool = False,
    clean_neg_frac: float = 0.0,
    probe_pool: ProbePool = "coverage",
    cv_classes: CvClasses = "garbage_truck",
) -> Path:
    """ckpts/resnet[_tvprep]/<pool>[_trucks]/<src_model>_<tgt_model>_<src_idx>_<tgt_idx>[_normalized]_<pool>[_trucks]

    with ``<pool>`` one of ``coverage`` / ``cleanneg<frac>`` / ``image``
    """
    cv_sfx = cv_classes_suffix(cv_classes)
    suffix = "_normalized" if normalized else ""
    suffix += probe_pool_suffix(probe_pool, clean_neg_frac) + cv_sfx
    return (
        get_git_root()
        / "ckpts"
        / f"resnet{preprocessing_suffix()}"
        / f"{probe_pool_dir(probe_pool, clean_neg_frac)}{cv_sfx}"
        / f"{src_model}_{tgt_model}_{src_idx}_{tgt_idx}{suffix}"
    )
