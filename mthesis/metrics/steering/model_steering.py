from pathlib import Path

import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader

from mthesis.config import Experiment
from mthesis.metrics.steering.probe_steering import make_symmetric_alphas
from mthesis.models.vision_models.mlp import MLP


def compute_model_steering(
    concept_vectors: dict[str, tuple[np.ndarray, np.ndarray]],
    model_path: Path,
    mnist_loaders: tuple[DataLoader, DataLoader, DataLoader],
    experiment: Experiment,
    layer_idx: int,
    n_alphas: int = 80,
    device: torch.device = torch.device("cuda"),
    restrict_to_experiment: bool = True,
) -> dict:
    """baseline: #example.pos / (#example.pos / #example.neg)
    Steer the model on MNIST test images along each unit-length
    concept direction, scaled by alpha, at the specified layer.
    """
    # Load trained MLP
    model = MLP.load_from_ckpt(ckpt_path=model_path, device=str(device))
    # Load MNIST test loader
    _, _, test_loader_mnist = mnist_loaders

    # Alpha range: log-spaced, symmetric around 0.
    alphas = make_symmetric_alphas(hi=150.0, n_alphas=n_alphas)

    # Just steer on the MNIST digits the models were trained on
    relevant_classes = experiment.model_digits
    images_subset, labels_subset = [], []
    for X_batch, y_batch in test_loader_mnist:
        if restrict_to_experiment:
            mask = torch.isin(y_batch, torch.tensor(list(relevant_classes)))
            if not mask.any():
                continue
            X_batch, y_batch = X_batch[mask], y_batch[mask]
        images_subset.append(X_batch)
        labels_subset.append(y_batch)

    X_test = torch.cat(images_subset).to(device)
    y_test = torch.cat(labels_subset).to(device)

    mask_ones = torch.isin(
        y_test, torch.tensor(list(experiment.pos), device=y_test.device)
    )

    # Steering
    curves: dict[str, list[float]] = {}
    for name, concept_param in concept_vectors.items():
        # normalize steering vector to unit length
        direction = concept_param[0] / (np.linalg.norm(concept_param[0]) + 1e-8)
        direction = torch.tensor(direction, dtype=torch.float32).to(device=device)

        pos_fractions = []
        for alpha in alphas:
            steer_vec = alpha * direction
            with torch.no_grad():
                # h' = h + \alpha * v
                logits = model(
                    X_test,
                    steering_vector=steer_vec,
                    layer_idx=layer_idx,
                    return_activations=False,
                )
            # model predicition
            preds = logits.argmax(dim=1)
            # prediction in example.pos or not?
            is_pos = torch.isin(
                preds, torch.tensor(list(experiment.pos), device=device)
            )
            pos_fractions.append(is_pos.float().mean().item())
        curves[name] = pos_fractions

    return {
        "alphas": alphas,
        "baseline": float(mask_ones.float().mean()),
        "curves": curves,
    }


def save_steering_npz(result: dict, path: Path) -> None:
    payload = {
        "alphas": np.asarray(result["alphas"]),
        "baseline": np.asarray(result["baseline"]),
    }
    payload.update({f"curve__{k}": np.asarray(v) for k, v in result["curves"].items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)  # type:ignore
    logger.info(f"Saved {path}")
