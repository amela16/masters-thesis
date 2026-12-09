import torch
from jaxtyping import Float
from torch.utils.data import DataLoader

from mthesis.utils.loaders import normalize_rows


def train_affine_mapping_with_ridge(
    train_loader: DataLoader,
    alpha: float = 1e-2,  # Regularization strength
    normalized: bool = False,  # fit on L2-row-normalized activations
) -> tuple[Float[torch.Tensor, "d_tgt d_src"], Float[torch.Tensor, " d_tgt"]]:
    """Also regulizes the Bias"""
    # Activations
    X = torch.cat([batch[0] for batch in train_loader], dim=0)  # Source Activations

    Y = torch.cat([batch[1] for batch in train_loader], dim=0)  # Target Activations

    if normalized:
        X, Y = normalize_rows(X), normalize_rows(Y)

    ones = torch.ones((X.shape[0], 1), device=X.device)
    X_aug = torch.cat([X, ones], dim=1)  # Matrix with bias

    # Ridge Regression Closed Form: W = (X_aug^T X_aug + alpha * I)^-1 X_aug^T Y
    # Calculate X_aug^T X_aug (Gram Matrix)
    XtX = torch.matmul(X_aug.T, X_aug)

    # Add regularization to the diagonal (Ridge), prevents the matrix from being singular
    n_features = XtX.shape[0]
    XtX_ridge = XtX + alpha * torch.eye(n_features, device=X_aug.device)

    # Calculate X_aug^T Y
    XtY = torch.matmul(X_aug.T, Y)

    # Solve linear system: (X_aug^t X_aug + alpha*I) * W = X_aug^tY
    sol = torch.linalg.solve(XtX_ridge, XtY)

    # Extract A and b
    A = sol[:-1, :].T
    b = sol[-1, :]

    return A, b
