from pathlib import Path

import joblib
import numpy as np
import torch
from jaxtyping import Float, Shaped
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader

from mthesis.utils.image_types import Transform


def gather_xy(
    loader: DataLoader, device: torch.device | None = None
) -> tuple[Shaped[torch.Tensor, "n ..."], Shaped[torch.Tensor, "n ..."]]:
    """Concatenate a loader's (X, Y) batches into two tensors.

    Replaces the ``torch.cat([b[0] for b in loader])`` / ``map(torch.cat, zip(*...))``
    idiom repeated across the affine-mapping trainers and metric tables. When
    ``device`` is given both tensors are moved there.
    """
    X = torch.cat([batch[0] for batch in loader], dim=0)
    Y = torch.cat([batch[1] for batch in loader], dim=0)
    if device is not None:
        X, Y = X.to(device), Y.to(device)
    return X, Y


def normalize_rows(X: Float[torch.Tensor, "n d"]) -> Float[torch.Tensor, "n d"]:
    """L2-normalize each row (sample) of X to unit norm."""
    return X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)


def concept_vectors_to_tensors(
    concept_vectors: dict, device: torch.device
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Convert a ``{name: (v, b)}`` concept-vector dict to float32 device tensors."""
    return {
        k: (
            torch.as_tensor(v).to(device=device, dtype=torch.float32),
            torch.as_tensor(b).to(device=device, dtype=torch.float32),
        )
        for k, (v, b) in concept_vectors.items()
    }


def load_resnet(name: str, device: torch.device) -> tuple[nn.Module, Transform]:
    """Deprecated alias for :func:`mthesis.models.vision_models.resnet.load_resnet`.

    Kept only so an external caller does not break. Do not use it in new code
    and do not reinstate a local copy: this one used to resolve the transform
    from the checkpoint's own ``input_size``, which silently runs a 160px
    checkpoint (a3_in1k) against a 224px one and leaves their token grids
    unpairable. The canonical loader pins a shared resolution.
    """
    from mthesis.models.vision_models.resnet import load_resnet as _load_resnet

    return _load_resnet(name, device)


def load_affine_mapping(
    filename: Path, device: torch.device
) -> tuple[
    Float[torch.Tensor, "d_out d_in"],
    Float[torch.Tensor, " d_out"],
    Float[torch.Tensor, " d_in"],
    Float[torch.Tensor, " d_out"],
]:
    """Load ``(A, b, mu_x, mu_y)`` from a numpy compressed file as torch tensors."""
    npzfile = np.load(filename)
    A = torch.from_numpy(npzfile["A"]).float().to(device=device)
    b = torch.from_numpy(npzfile["b"]).float().to(device=device)
    if "mu_x" in npzfile and "mu_y" in npzfile:
        mu_x = torch.from_numpy(npzfile["mu_x"]).float().to(device=device)
        mu_y = torch.from_numpy(npzfile["mu_y"]).float().to(device=device)
        return A, b, mu_x, mu_y
    in_dim = A.shape[1]
    out_dim = A.shape[0]
    return A, b, torch.zeros(in_dim, device=device), torch.zeros(out_dim, device=device)


def load_classifier(classifier_path: Path) -> LogisticRegression:
    """@param classifier_path: path to the classifier
    @return: classifier
    w = classifier.coef_[0]
    b = classifier.intercept_[0]
    """
    if not classifier_path.exists():
        raise FileNotFoundError(f"Data file not found: {classifier_path}")

    if classifier_path.suffix == ".joblib":
        classifier = joblib.load(classifier_path)  # load classifier
    else:
        raise ValueError(f"Unknown classifier file type: {classifier_path.suffix}")
    return classifier
