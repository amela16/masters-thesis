"""GradientShap (expected gradients) pixel attributions for a scalar-output model."""

import torch
from torch import nn

NOISE_STD = 0.1  # smooths the single black baseline into a baseline distribution


def gradient_shap(
    model: nn.Module,
    x: torch.Tensor,
    baseline: torch.Tensor,
    n_samples: int,
    chunk: int,
    seed: int,
) -> tuple[torch.Tensor, float]:
    """Mean of (x - b) * grad f(b + a (x - b)) over noisy baselines b, a ~ U(0, 1).

    Returns the (C, H, W) attribution and its completeness gap
    |sum(attr) - (f(x) - f(baseline))|, which shrinks as n_samples grows.
    """
    gen = torch.Generator(device=x.device).manual_seed(seed)
    total = torch.zeros_like(x[0])
    for start in range(0, n_samples, chunk):
        n = min(chunk, n_samples - start)
        noise = NOISE_STD * torch.randn(
            (n, *x.shape[1:]), generator=gen, device=x.device
        )
        b = baseline + noise
        alpha = torch.rand((n, 1, 1, 1), generator=gen, device=x.device)
        point = (b + alpha * (x - b)).requires_grad_(True)
        (grad,) = torch.autograd.grad(model(point).sum(), point)
        total += ((x - b) * grad).sum(dim=0)
    attr = total / n_samples
    with torch.no_grad():
        delta = model(x)[0] - model(baseline)[0]
    return attr, abs(attr.sum().item() - delta.item())
