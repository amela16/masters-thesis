import torch
from jaxtyping import Float
from torch.utils.data import DataLoader

from mthesis.utils.loaders import normalize_rows


def train_orthogonal_affine_mapping(
    train_loader: DataLoader,
    normalized: bool = False,  # fit on L2-row-normalized activations
) -> tuple[Float[torch.Tensor, "d_tgt d_src"], Float[torch.Tensor, " d_tgt"]]:
    # Center Activations
    X = torch.cat([batch[0] for batch in train_loader], dim=0)  # source activations
    Y = torch.cat([batch[1] for batch in train_loader], dim=0)  # target activations

    if normalized:
        X, Y = normalize_rows(X), normalize_rows(Y)

    mu_x = X.mean(dim=0)
    mu_y = Y.mean(dim=0)

    X_c = X - mu_x
    Y_c = Y - mu_y

    # Compute singularvaluedecomposition of Crosscovariance Matrix
    M = torch.matmul(X_c.t(), Y_c).double()  # crosscovariance matrix
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)  # singular value decomposition

    # Correct Sign (positive determinate)
    d = torch.det(torch.matmul(U, Vh))
    D = torch.diag(
        torch.cat(
            [torch.ones(U.shape[1] - 1, device=X.device, dtype=M.dtype), d.unsqueeze(0)]
        )
    )
    R = torch.matmul(U, torch.matmul(D, Vh)).to(X.dtype)
    A = R.t()

    # Calculate bias: y = xR + b => b = mu_y - mu_x @ R
    b = mu_y - torch.matmul(mu_x, R)

    return A, b
