from pathlib import Path

import torch
import torch.nn as nn

from mthesis.models.vision_models.resnet import run_stages, stages_after, stages_upto
from mthesis.utils.loaders import load_affine_mapping


class StitchedResNet(nn.Module):
    def __init__(
        self,
        src_model: nn.Module,
        tgt_model: nn.Module,
        A_ckpt: Path,
        cut_layer: str,
        device: torch.device,
    ) -> None:
        """Args:
        src_model:  timm model
        tgt_model:  timm model
        A_ckpt:     .npz affine map (source-space -> target-space)
        cut_layer:  layer on which we stitch the Resnet together
        """
        super().__init__()
        self.src_model = src_model
        self.tgt_model = tgt_model
        self.cut_layer = cut_layer

        if not str(A_ckpt).lower().endswith(".npz"):
            raise ValueError(f"A checkpoint must be an .npz file, got: {A_ckpt}")

        # A: (out_channels, in_channels) -> 1x1 conv weight (out, in, 1, 1).
        A, bA, _, _ = load_affine_mapping(filename=A_ckpt, device=device)
        out_c, in_c = A.shape
        self.A = nn.Conv2d(in_c, out_c, kernel_size=1).to(device)
        with torch.no_grad():
            self.A.weight.copy_(A.view(out_c, in_c, 1, 1))
            self.A.bias.copy_(bA)  # type: ignore

    def forward(
        self, x: torch.Tensor, steering_vector: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = run_stages(self.src_model, x, stages_upto(self.cut_layer))
        x = self.A(x)
        if steering_vector is not None:
            x = x + steering_vector
        x = run_stages(self.tgt_model, x, stages_after(self.cut_layer))
        return x
