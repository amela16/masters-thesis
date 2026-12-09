"""LRP on timm ResNets: the canonizer keeps the function and conserves relevance."""

import numpy as np
import pytest
import timm
import torch

from mthesis.explainable.lrp import TimmResNetCanonizer, lrp
from mthesis.explainable.resnet_watermark_explanations import StitchedResnetClassifier

WIDTH = {"resnet18": 512, "resnet50": 2048}


def _stitched(arch: str) -> StitchedResnetClassifier:
    torch.manual_seed(0)
    model = timm.create_model(arch, pretrained=False).eval()
    # timm zero-inits each block's last BN, which would route all relevance
    # through the shortcut and hide a missing residual split.
    for bn in model.modules():
        if isinstance(bn, torch.nn.BatchNorm2d):
            torch.nn.init.uniform_(bn.get_parameter("weight"), 0.5, 1.5)
            torch.nn.init.uniform_(bn.get_buffer("running_var"), 0.5, 1.5)
    v = np.random.default_rng(0).standard_normal((1, WIDTH[arch]))
    return StitchedResnetClassifier(
        model, "layer4", v, np.zeros(1), torch.device("cpu"), tau=1.0
    )


@pytest.mark.parametrize("arch", list(WIDTH))
def test_canonizer_keeps_and_restores_function(arch: str) -> None:
    head = _stitched(arch)
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        ref = head(x)
        instances = TimmResNetCanonizer().apply(head)
        canonized = head(x)
        for instance in instances:
            instance.remove()
        restored = head(x)
    torch.testing.assert_close(canonized, ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(restored, ref)


@pytest.mark.parametrize("arch", list(WIDTH))
def test_lrp_conserves_relevance_through_residuals(arch: str) -> None:
    head = _stitched(arch)
    x = torch.rand(1, 3, 64, 64)
    relevance, gap = lrp(head, x, torch.zeros_like(x), torch.ones_like(x))
    assert relevance.shape == x.shape[1:]
    assert gap < 1e-2 * abs(head(x).item())
