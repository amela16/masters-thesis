"""Read precomputed activations back from the per-run ``.h5`` files.

:mod:`mthesis.preprocess.compute_activations` writes one HDF5 file per model with
the schema

    <split>/layer_<L>   float array (N, dim)   post-cut activations
    <split>/y           int array   (N,)       raw (multi-class) labels
    <split>/X           optional, the input images

for ``split in {train, val, test}``. The helpers here turn those files into the
inputs the probe/map/metric code expects:

* :func:`generate_binary_activations` -- one split as ``(X, y_binary, mean)``
  numpy arrays, for fitting a probe.
* :func:`get_activations_binary_loaders` -- all three splits as binary-labelled
  ``DataLoader``s, for the metric/steering code.
* :func:`affine_loader` -- paired source/target
  activation loaders (no labels), for fitting the affine map.

Ported from the thesis ``src/run_utils.py``.
"""

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from mthesis.config import Split
from mthesis.run.config import load_h5_split


def _check_classes(pos_class: set[int], neg_class: set[int]) -> None:
    if not pos_class:
        raise ValueError("pos_class must not be empty.")
    if not neg_class:
        raise ValueError("neg_class must not be empty.")
    overlap = pos_class & neg_class
    if overlap:
        raise ValueError(f"pos_class and neg_class overlap: {overlap}")


def generate_binary_activations(
    pos_class: set[int],
    neg_class: set[int],
    h5_path: Path,
    split: Split = "train",
    layer_idx: int = 2,
    centered: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one split as ``(X, y_binary, mean)``.

    ``y_binary`` is 1 for ``pos_class`` labels, 0 for ``neg_class``; other
    labels are dropped. When ``centered`` the per-feature training mean is
    subtracted from ``X`` and returned as ``mean`` (so a probe's intercept can
    be rebased); otherwise ``mean`` is zeros. Centering is only valid on the
    train split (no stored mean for val/test).
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid split: {split}")
    if centered and split != "train":
        raise ValueError("Centering is only defined on the train split.")
    if not h5_path.exists():
        raise FileNotFoundError(f"Activation file not found: {h5_path}")
    _check_classes(pos_class, neg_class)

    with h5py.File(h5_path, "r") as f:
        activations = np.array(f[split][f"layer_{layer_idx}"])  # type: ignore[index]
        labels = np.array(f[split]["y"])  # type: ignore[index]
    if activations.shape[0] != labels.shape[0]:
        raise ValueError(
            f"{activations.shape[0]} activations but {labels.shape[0]} labels."
        )

    if centered:
        mean = activations.mean(axis=0)
        activations = activations - mean
    else:
        mean = np.zeros(activations.shape[1], dtype=activations.dtype)

    valid = np.isin(labels, list(pos_class)) | np.isin(labels, list(neg_class))
    X = activations[valid]
    y_binary = np.isin(labels[valid], list(pos_class)).astype(int)
    return X, y_binary, mean


def get_activations_binary_loaders(
    pos_class: set[int],
    neg_class: set[int],
    h5_path: Path,
    center: bool,
    layer_idx: int = 2,
    device: torch.device = torch.device("cuda"),
    batch_size: int = 128,
) -> dict[str, DataLoader]:
    """All three splits as binary-labelled ``DataLoader``s keyed by split.

    When ``center`` the train mean is subtracted from every split (train mean
    reused for val/test), matching the probe's centering convention.
    """
    if not h5_path.exists():
        raise FileNotFoundError(f"Activation file not found: {h5_path}")
    _check_classes(pos_class, neg_class)

    loaders: dict[str, DataLoader] = {}
    train_mean: torch.Tensor | None = None
    with h5py.File(h5_path, "r") as f:
        for split in ("train", "val", "test"):
            activations = torch.from_numpy(
                f[split][f"layer_{layer_idx}"][:]  # type: ignore
            ).to(device=device, dtype=torch.float32)
            labels = np.array(f[split]["y"])  # type: ignore

            valid = np.isin(labels, list(pos_class)) | np.isin(labels, list(neg_class))
            activations = activations[valid]  # type: ignore
            y_binary = torch.from_numpy(
                np.isin(labels[valid], list(pos_class)).astype(int)
            ).to(device)
            if y_binary.shape[0] != activations.shape[0]:
                raise ValueError(
                    f"{activations.shape[0]} activations but {y_binary.shape[0]} labels."
                )

            if center:
                if split == "train":
                    train_mean = activations.mean(dim=0, keepdim=True)
                if train_mean is None:
                    raise RuntimeError("train_mean was not computed.")
                activations = activations - train_mean

            loaders[split] = DataLoader(
                TensorDataset(activations, y_binary),
                batch_size=batch_size,
                shuffle=False,
            )
    return loaders


def affine_loader(
    src_A_path: Path,
    tgt_A_path: Path,
    device: torch.device,
    src_idx: int,
    tgt_idx: int,
    split: Split = "train",
    batch_size: int = 4096,
) -> DataLoader:
    """Load activations for just one split"""
    X_src = load_h5_split(src_A_path, src_idx, split)
    X_tgt = load_h5_split(tgt_A_path, tgt_idx, split)
    if X_src.shape[0] != X_tgt.shape[0]:
        raise ValueError(
            f"source/target A row count mismatch: {X_src.shape[0]} vs {X_tgt.shape[0]}"
        )
    X_src_t = torch.from_numpy(X_src).to(device=device, dtype=torch.float32)
    X_tgt_t = torch.from_numpy(X_tgt).to(device=device, dtype=torch.float32)
    return DataLoader(
        TensorDataset(X_src_t, X_tgt_t), batch_size=batch_size, shuffle=False
    )
