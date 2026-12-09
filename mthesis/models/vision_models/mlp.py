"""Main experiment:
784 -> 128 -> 64  -> 32 -> 10 (default), file: params/mlp/mlp_128_64_32.yaml

Architecture robustness:
784 -> 64  -> 32  -> 16 -> 10,           file: params/mlp/mlp_64_32_16_robustness.yaml
784 -> 256 -> 128 -> 64 -> 10,           file: params/mlp/mlp_256_128_64_robustness.yaml
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from loguru import logger
from torch.utils.data import DataLoader

from mthesis.utils.progress import track


class MLP(nn.Module):
    def __init__(
        self,
        dim_in: int = 784,  # 28 * 28
        hidden_dims: tuple[int, int, int] = (128, 64, 32),
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        h1, h2, h3 = hidden_dims

        self.flatten = nn.Flatten()

        self.layer1 = nn.Linear(dim_in, h1)
        self.act1 = nn.ReLU()

        self.layer2 = nn.Linear(h1, h2)
        self.act2 = nn.ReLU()

        self.layer3 = nn.Linear(h2, h3)
        self.act3 = nn.ReLU()

        self.classifier = nn.Linear(h3, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        steering_vector: torch.Tensor | None = None,
        layer_idx: int | None = None,
        return_activations: bool | None = False,
    ) -> torch.Tensor:
        x = self.flatten(x)

        # Layer 1
        x = self.layer1(x)
        x = self.act1(x)
        if layer_idx == 1 and steering_vector is not None:
            x = x + steering_vector
        if layer_idx == 1 and return_activations:
            return x

        # Layer 2
        x = self.layer2(x)
        x = self.act2(x)
        if layer_idx == 2 and steering_vector is not None:
            x = x + steering_vector
        if layer_idx == 2 and return_activations:
            return x

        # Layer 3
        x = self.layer3(x)
        x = self.act3(x)
        if layer_idx == 3 and steering_vector is not None:
            x = x + steering_vector
        if layer_idx == 3 and return_activations:
            return x

        return self.classifier(x)

    @classmethod
    def load_from_ckpt(
        cls, ckpt_path: Path, device: str | torch.device = "cuda"
    ) -> MLP:
        state_dict = torch.load(
            ckpt_path, map_location=torch.device(device), weights_only=True
        )

        # Infer architecture from checkpoint weights
        dim_in = state_dict["layer1.weight"].shape[1]
        h1 = state_dict["layer1.weight"].shape[0]
        h2 = state_dict["layer2.weight"].shape[0]
        h3 = state_dict["layer3.weight"].shape[0]
        num_classes = state_dict["classifier.weight"].shape[0]

        model = cls(dim_in=dim_in, hidden_dims=(h1, h2, h3), num_classes=num_classes)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        return model


def accuracy_mlp(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
    return 100.0 * correct / total


def train_mlp(
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    model_name: str,
    save_path: Path,
    epochs: int = 5,
    lr: float = 1e-3,
    hidden_dims: tuple[int, int, int] = (128, 64, 32),
) -> MLP:
    """Train a fresh MLP, saving the best-val checkpoint to ``save_path``.

    Faithful port of the thesis ``two_models.train_model`` (Adam + StepLR,
    best-val checkpointing).
    """
    model = MLP(hidden_dims=hidden_dims).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    best_acc = 0.0
    logger.info(f"--- Training {model_name} on {device} ---")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in track(
            train_loader, f"{model_name} epoch {epoch + 1}/{epochs}"
        ):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        val_acc = accuracy_mlp(model, val_loader, device)
        scheduler.step()
        logger.info(
            f"Epoch {epoch + 1}/{epochs} | Loss: {running_loss / len(train_loader):.4f} "
            f"| Val Acc: {val_acc:.2f}%"
        )
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)
            logger.info(f"New best {model_name} saved to {save_path}")

    return model
