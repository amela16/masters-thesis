"""Steer the Clever Hans square out of a target MLP with a square probe fitted on a source MLP.

The square probe is the diff-of-means of the same images with and without the
square, so it encodes the artifact alone. It is fitted on a source model's
activations, pushed forward through an affine map into the target's layer and
added there, as in model steering: ``h' = h + alpha * v / |v|``, so alpha < 0
removes the square and alpha > 0 adds it.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from mthesis.explainable.mlp_clever_hans import Behaviour, behaviour_metrics, predict
from mthesis.models.affine_mappings.train_ortho_mapping import (
    train_orthogonal_affine_mapping,
)
from mthesis.models.affine_mappings.train_ridge_regression_mapping import (
    train_affine_mapping_with_ridge,
)
from mthesis.models.probes.diff_means_probes import train_diff_means_probe
from mthesis.models.vision_models.mlp import MLP
from mthesis.transfer.concept_vectors import ConceptVector
from mthesis.transfer.forward_transfer import forward_transfer

BATCH = 8192


class RemovalRow(Behaviour):
    concept: str
    run: int
    vector: str
    alpha: float
    condition: str


def layer_activations(model: MLP, images: torch.Tensor, layer_idx: int) -> np.ndarray:
    """Post-ReLU activations of ``layer_idx`` for all images."""
    device = next(model.parameters()).device
    with torch.inference_mode():
        batches = [
            model(x.to(device), layer_idx=layer_idx, return_activations=True).cpu()
            for x in images.split(BATCH)
        ]
    return torch.cat(batches).numpy()


def square_probe(clean_acts: np.ndarray, stamped_acts: np.ndarray) -> ConceptVector:
    """Diff-of-means probe for 'has the square' on paired activations."""
    X = np.concatenate([clean_acts, stamped_acts])
    y = np.r_[np.zeros(len(clean_acts)), np.ones(len(stamped_acts))]
    return train_diff_means_probe(X, y)


def fit_maps(
    src_acts: np.ndarray, tgt_acts: np.ndarray, device: torch.device
) -> dict[str, np.ndarray]:
    """Linear part A of the orthogonal, least-squares and identity map from source to target activations."""
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(src_acts).to(device),
            torch.from_numpy(tgt_acts).to(device),
        ),
        batch_size=BATCH,
    )
    A_ortho, _ = train_orthogonal_affine_mapping(loader)
    A_ls, _ = train_affine_mapping_with_ridge(loader)
    return {
        "ortho": A_ortho.cpu().numpy(),
        "ls": A_ls.cpu().numpy(),
        "identity": np.eye(tgt_acts.shape[1], dtype=np.float32),
    }


def transfer_probe(
    probe: ConceptVector, maps: dict[str, np.ndarray]
) -> dict[str, ConceptVector]:
    """The probe pushed forward through every map, named fwd_<map>."""
    return {f"fwd_{name}": forward_transfer(*probe, A) for name, A in maps.items()}


def removal_rows(
    model: MLP,
    conditions: dict[str, torch.Tensor],
    labels: torch.Tensor,
    vectors: dict[str, ConceptVector],
    alphas: np.ndarray,
    layer_idx: int,
    digits: list[int],
    pos: set[int],
    neg: set[int],
    meta: tuple[str, int],
) -> list[RemovalRow]:
    """Behaviour of the steered model per vector, alpha and test condition; ``meta`` is (concept, run)."""
    device = next(model.parameters()).device
    rows = []
    for name, (v, _) in vectors.items():
        direction = torch.tensor(v.reshape(-1), dtype=torch.float32, device=device)
        direction /= direction.norm() + 1e-8
        for alpha in alphas:
            steering = (float(alpha) * direction, layer_idx)
            for condition, images in conditions.items():
                metrics = behaviour_metrics(
                    predict(model, images, digits, steering), labels, pos, neg
                )
                rows.append(
                    RemovalRow(
                        concept=meta[0],
                        run=meta[1],
                        vector=name,
                        alpha=float(alpha),
                        condition=condition,
                        **metrics.model_dump(),
                    )
                )
    return rows


def select_alpha(frame: pd.DataFrame) -> pd.DataFrame:
    """Test rows at the alpha with the best validation accuracy per vector and condition; ties go to the smallest |alpha|."""
    keys = ["concept", "run", "vector", "condition"]
    val = frame[frame["split"] == "val"]
    val = val.iloc[val["alpha"].abs().argsort(kind="stable")]
    best = val.loc[val.groupby(keys)["accuracy"].idxmax(), [*keys, "alpha", "accuracy"]]
    test = frame[frame["split"] == "test"].drop(columns="split")
    return best.rename(columns={"accuracy": "val_accuracy"}).merge(
        test, on=[*keys, "alpha"]
    )
