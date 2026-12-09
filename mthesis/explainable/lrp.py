"""LRP pixel attributions for scalar-output models on timm ResNet backbones."""

from collections.abc import Sequence
from functools import partial

import torch
from timm.models.resnet import BasicBlock, Bottleneck
from torch import nn
from zennit.canonizers import (
    AttributeCanonizer,
    CompositeCanonizer,
    SequentialMergeBatchNorm,
)
from zennit.composites import EpsilonGammaBox
from zennit.core import Hook
from zennit.layer import Sum

# Residual branch and final activation of each block, in timm's forward order.
type BlockLayout = tuple[tuple[str, ...], str]

BASIC_LAYOUT: BlockLayout = (
    ("conv1", "bn1", "drop_block", "act1", "aa", "conv2", "bn2"),
    "act2",
)
BOTTLENECK_LAYOUT: BlockLayout = (
    (
        "conv1",
        "bn1",
        "act1",
        "conv2",
        "bn2",
        "drop_block",
        "act2",
        "aa",
        "conv3",
        "bn3",
    ),
    "act3",
)


def _residual_forward(
    block: BasicBlock | Bottleneck, branch: tuple[str, ...], act: str, x: torch.Tensor
) -> torch.Tensor:
    out = x
    for name in branch:
        out = block.get_submodule(name)(out)
    shortcut = x if block.downsample is None else block.downsample(x)
    summed = block.get_submodule("canonizer_sum")(torch.stack([shortcut, out], -1))
    return block.get_submodule(act)(summed)


class TimmResNetBlockCanonizer(AttributeCanonizer):
    """Routes the in-place residual add of timm blocks through a hookable Sum.

    Without it the add passes the full relevance to both branches, doubling it
    at every block. Assumes plain (no SE) blocks in eval mode.
    """

    def __init__(self) -> None:
        super().__init__(self._attribute_map)

    @staticmethod
    def _attribute_map(name: str, module: nn.Module) -> dict[str, object] | None:
        if isinstance(module, BasicBlock):
            layout = BASIC_LAYOUT
        elif isinstance(module, Bottleneck):
            layout = BOTTLENECK_LAYOUT
        else:
            return None
        forward = partial(_residual_forward, module, *layout)
        return {"forward": forward, "canonizer_sum": Sum()}


class TimmResNetCanonizer(CompositeCanonizer):
    """zennit's ResNetCanonizer for timm instead of torchvision ResNets."""

    def __init__(self) -> None:
        super().__init__((SequentialMergeBatchNorm(), TimmResNetBlockCanonizer()))


def lrp(
    model: nn.Module,
    x: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    layer_map: Sequence[tuple[tuple[type[nn.Module], ...], Hook]] = (),
) -> tuple[torch.Tensor, float]:
    """EpsilonGammaBox LRP of the scalar output, seeded with the output itself.

    ``low``/``high`` are the per-pixel input bounds of the ZBox input rule;
    ``layer_map`` rules take precedence over the composite's own.
    Returns the (C, H, W) relevance and its conservation gap
    |sum(relevance) - f(x)|, the share absorbed by biases and stabilizers.
    """
    relevance, gaps = lrp_batch(model, x, low, high, layer_map)
    return relevance[0], gaps[0].item()


def lrp_batch(
    model: nn.Module,
    x: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    layer_map: Sequence[tuple[tuple[type[nn.Module], ...], Hook]] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`lrp` of every sample of a batch: (B, C, H, W) relevance and (B,) gaps.

    Each sample's relevance depends only on its own forward pass, as long as
    the model mixes no samples (eval mode).
    """
    composite = EpsilonGammaBox(
        low=low,
        high=high,
        layer_map=list(layer_map),
        canonizers=[TimmResNetCanonizer()],
    )
    x = x.detach().requires_grad_(True)
    with composite.context(model) as modified:
        out = modified(x)
        (relevance,) = torch.autograd.grad(out, x, grad_outputs=out)
    gaps = (relevance.flatten(1).sum(dim=1) - out.detach().reshape(len(x))).abs()
    return relevance, gaps
