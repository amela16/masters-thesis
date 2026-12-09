from pathlib import Path

import pandas as pd
import torch
from loguru import logger
from torch.utils.data import DataLoader

from mthesis.models.vision_models.mlp import MLP
from mthesis.models.vision_models.stitched_mlp import StitchedMLP


def calculate_model_accuracies(
    model_path: Path,
    data_loaders: tuple[DataLoader, DataLoader, DataLoader],
    save_path: Path,
    device: torch.device,
    model_name: str,
    stitched_mlp: bool = False,
    splits: tuple[str, ...] = ("Train", "Val", "Test"),
) -> list:
    """@param model: MLP model, StitchedMLP model
    @param test_loader: test loader, MNIST
    @param device: device
    @return: accuracy
    """
    num_loaders = len(data_loaders)
    if len(data_loaders) != len(splits):
        raise ValueError(
            f"We have {len(data_loaders)} dataloaders but just {len(splits)} splits."
        )
    model_cls: type[MLP] | type[StitchedMLP] = StitchedMLP if stitched_mlp else MLP
    model = model_cls.load_from_ckpt(ckpt_path=model_path, device=device)
    results = []
    for i in range(num_loaders):
        loader = data_loaders[i]
        if type(loader) is not DataLoader:
            raise ValueError("Loader is not of type DataLoaders")
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)  # shape (batch_size,10) #type: ignore
                predicted = torch.argmax(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = correct / total
        result = {
            "model": model_name,
            "split": splits[i],
            "acc": acc,
        }
        results.append(result)

    df = pd.DataFrame(results, columns=["model", "split", "acc"])  # type: ignore
    df.to_csv(save_path, index=False)
    logger.info(f"Save Model Accuracies in: {save_path}.")
    return results


def stitching_table(
    preds: dict[str, torch.Tensor], labels: torch.Tensor, target: str = "Target"
) -> pd.DataFrame:
    """Top-1 accuracy and agreement with ``target`` per model, from predictions on the same images."""
    return pd.DataFrame(
        [
            {
                "model": name,
                "accuracy": float((p == labels).float().mean()),
                "agreement_with_target": float((p == preds[target]).float().mean()),
            }
            for name, p in preds.items()
        ]
    )
