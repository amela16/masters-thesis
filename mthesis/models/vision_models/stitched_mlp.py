from pathlib import Path

import torch
import torch.nn as nn
from loguru import logger

from mthesis.models.vision_models.mlp import MLP
from mthesis.utils.loaders import load_affine_mapping
from mthesis.utils.paths import get_git_root


def extract_part_mlp(
    checkpoint: Path, start: bool, layer_idx: int, device: str | torch.device
) -> nn.Sequential:
    """Extracts part of the MLP based on the N-th ReLU occurrence.

    Args:
        checkpoint: MLP checkpoint to load.
        start: keep the part before the cut instead of the part after it.
        layer_idx: after the layer_idx-th ReLU the second part starts.
        device: device to load the model onto.
    """
    if hasattr(MLP, "load_from_ckpt"):
        model = MLP.load_from_ckpt(checkpoint, device=device)
    else:
        raise ValueError("MLP does not have a load_from_ckpt method.")

    layers = list(model.children())
    indices = [i for i, layer in enumerate(layers) if isinstance(layer, nn.ReLU)]

    if not (1 <= layer_idx <= len(indices)):
        raise ValueError(f"layer_idx must be between 1 and {len(indices)}")

    cut_point = indices[layer_idx - 1]

    if start:
        # Part 1: Keep layers up to and including the activation (ReLU)
        selected_layers = layers[: cut_point + 1]
    else:
        # Part 2: Keep layers strictly after the activation
        selected_layers = layers[cut_point + 1 :]

    return nn.Sequential(*selected_layers)


class StitchedMLP(nn.Module):
    def __init__(
        self,
        src_model_ckpt: Path,
        tgt_model_ckpt: Path,
        A_ckpt: Path,
        src_layer_idx: int,
        tgt_layer_idx: int,
        device: torch.device,
    ) -> None:
        super().__init__()

        # Load Parts
        self.part1 = extract_part_mlp(
            checkpoint=src_model_ckpt,
            start=True,
            layer_idx=src_layer_idx,
            device=device,
        ).to(device)
        self.part2 = extract_part_mlp(
            checkpoint=tgt_model_ckpt,
            start=False,
            layer_idx=tgt_layer_idx,
            device=device,
        ).to(device)

        # Load Affine Mapping | A: (out_dim, in_dim), bA: (out_dim,)
        if str(A_ckpt).lower().endswith(".npz"):
            A, bA, mu_x, mu_y = load_affine_mapping(filename=A_ckpt, device=device)
            out_features, in_features = A.shape
            self.A: nn.Linear = nn.Linear(in_features, out_features)

            with torch.no_grad():
                self.A.weight.copy_(A)
                self.A.bias.copy_(bA)
            self.A.to(device)
            self.mu_x = mu_x.to(device)
            self.mu_y = mu_y.to(device)
        else:
            raise ValueError(f"Checkpoint A must be an .npz file, got: {A_ckpt}")

    def forward(
        self, x: torch.Tensor, steering_vector: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.part1(x).to(self.A.weight.device)
        x = self.A(x)

        if steering_vector is not None:
            x = x + steering_vector
        x = self.part2(x)
        return x

    @classmethod
    def load_from_ckpt(cls, ckpt_path: Path, device: torch.device) -> StitchedMLP:
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)

        # Support both plain state_dict saves and bundled saves
        if isinstance(checkpoint, dict) and "init_args" in checkpoint:
            init_args = checkpoint["init_args"]
            state_dict = checkpoint["state_dict"]
        else:
            raise ValueError("Checkpoint does not contain init_args. ")

        stitched_model = cls(
            src_model_ckpt=Path(init_args["src_model_ckpt"]),
            tgt_model_ckpt=Path(init_args["tgt_model_ckpt"]),
            A_ckpt=Path(init_args["A_ckpt"]),
            src_layer_idx=init_args["src_layer_idx"],
            tgt_layer_idx=init_args["tgt_layer_idx"],
            device=device,
        )
        stitched_model.load_state_dict(state_dict)
        stitched_model.to(device)
        stitched_model.eval()
        return stitched_model


if __name__ == "__main__":
    file_name = "run_0"
    m1_file = get_git_root() / f"ckpts/mlp/m1_{file_name}.pth"
    m2_file = get_git_root() / f"ckpts/mlp/m2_{file_name}.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = get_git_root() / f"results/mlp/{file_name}"
    A_file = output_dir / "gd_affine_mapping_centered.npz"

    if not m1_file.exists() or not m2_file.exists() or not A_file.exists():
        raise ValueError("One or more checkpoint files not found.")
    else:
        stitched_model = StitchedMLP(
            src_model_ckpt=m1_file,
            tgt_model_ckpt=m2_file,
            A_ckpt=A_file,
            src_layer_idx=2,
            tgt_layer_idx=2,
            device=device,
        )
        logger.info("Stitched model initialized successfully.")
        logger.info(stitched_model)
        # torch.save(
        # {
        #     "state_dict": stitched_model.state_dict(),
        #     "init_args": {
        #         "checkpoint_m1": str(m1_file),
        #         "checkpoint_m2": str(m2_file),
        #         "checkpoint_A": str(A_file),
        #         "layer_idx_m1": 2,
        #         "layer_idx_m2": 2,
        #     },
        # },
        # stitched_model_path,
        # )
