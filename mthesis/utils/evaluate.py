import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader


def evaluate_affine_mapping(
    loader: DataLoader,
    A: torch.Tensor,
    b: torch.Tensor,
    device: torch.device = torch.device("cuda"),
) -> dict[str, float]:
    mse_loss = 0.0
    cos_sim = 0.0
    total_samples = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            # Consistent application: y_hat = x @ A.T + b
            y_hat = F.linear(x, A, b)

            mse_loss += F.mse_loss(y_hat, y, reduction="sum").item()
            cos_sim += F.cosine_similarity(y_hat, y).sum().item()
            total_samples += x.size(0)

    return {"mse": mse_loss / total_samples, "avg_cosine_sim": cos_sim / total_samples}


def evaluate_classifier(
    classifier: LogisticRegression,
    X: np.ndarray,
    y: np.ndarray,
) -> float:
    """Predicts classes and returns accuracy score."""
    y_pred = classifier.predict(X)
    return accuracy_score(y, y_pred)
