#!/usr/bin/env python3
"""Compare pretrained ResNeT models ImageNet predictions with/without a watermark and save confusion matrices + summary metrics."""

import random
from collections.abc import Callable
from pathlib import Path
from typing import Final, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import timm
import torch
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.datasets import ImageFolder

from mthesis.preprocess.apply_watermark import apply_watermark
from mthesis.utils.paths import get_git_root
from mthesis.utils.progress import track
from mthesis.utils.tables import table_text

# ============================================================
# Configuration
# ============================================================
DATA_ROOT = Path("/home/space/datasets/imagenet_torchvision/data/val")
OUTPUT_DIR = Path("/home/amela16/mthesis/ckpts/resnet/watermark_effect")

CLASS_SELECTORS = ["garbage truck", "tow truck", "fire engine", "pickup", "moving van"]
TARGET_CLASS = "garbage truck"

SAMPLES_PER_CLASS = 50
BATCH_SIZE = 32
NUM_WORKERS = 4
RANDOM_SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_SPECS = {
    "source": ("resnet18.a1_in1k", None),
    "target": ("resnet18.tv_in1k", None),
}
VARIANT_KEYS = ("clean", "watermark")

# This PNG already has its own baked-in alpha channel (opaque letter strokes,
# transparent elsewhere) -- load it as-is (see load_watermark() below).
WATERMARK_PATH = (
    get_git_root()
    / "data"
    / "resnet"
    / "imagenet"
    / "watermarks"
    / "watermark_garbagetruck.png"
)
WATERMARK_POSITION: Final = "center"
WATERMARK_OPACITY = 0.50
WATERMARK_SCALE = 0.90
WATERMARK_MARGIN = 0.00  # fraction of image width, not pixels

BLUE_CMAP = LinearSegmentedColormap.from_list(
    "blue",
    [
        "#f7fbff",
        "#deebf7",
        "#c6dbef",
        "#9ecae1",
        "#6baed6",
        "#4292c6",
        "#2171b5",
        "#084594",
    ],
)


# ============================================================
# Dataset
# ============================================================
type Sample = tuple[str, int, int]
type Item = tuple[Image.Image, int, int, str]
type Transform = Callable[[Image.Image], torch.Tensor]


class SelectedImageDataset(Dataset[Item]):
    """samples: list of (image_path, global_class_index, local_class_index)."""

    def __init__(self, samples: list[Sample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Item:
        image_path, global_label, local_label = self.samples[index]
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        return image, global_label, local_label, image_path


def pil_collate(
    batch: list[Item],
) -> tuple[list[Image.Image], torch.Tensor, torch.Tensor, list[str]]:
    images, global_labels, local_labels, paths = zip(*batch, strict=False)
    return (
        list(images),
        torch.tensor(global_labels, dtype=torch.long),
        torch.tensor(local_labels, dtype=torch.long),
        list(paths),
    )


# ============================================================
# ImageNet classes
# ============================================================
def get_imagenet_class_names() -> list[str]:
    """Standard 1,000 ImageNet class names, in the order model logits use."""
    return list(models.ResNet50_Weights.DEFAULT.meta["categories"])


def resolve_class_selector(
    selector: str | int, imagenet_class_names: list[str], wnids: list[str]
) -> int:
    """Resolve a class via integer index, WNID (e.g. n04461696), exact name, or unique substring."""
    selector = str(selector).strip()

    if selector.isdigit():
        index = int(selector)
        if not 0 <= index < len(imagenet_class_names):
            raise ValueError(f"Invalid ImageNet index: {index}")
        return index

    if selector in wnids:
        return wnids.index(selector)

    exact_matches = [
        i for i, name in enumerate(imagenet_class_names) if name == selector
    ]
    if len(exact_matches) == 1:
        return exact_matches[0]

    substring_matches = [
        i for i, name in enumerate(imagenet_class_names) if selector in name
    ]
    if len(substring_matches) == 1:
        return substring_matches[0]
    if not substring_matches:
        raise ValueError(f"Could not find ImageNet class: {selector!r}")

    matches = "\n".join(f"{i}: {imagenet_class_names[i]}" for i in substring_matches)
    raise ValueError(f"Class name {selector!r} is ambiguous.\nMatches:\n{matches}")


def select_images(
    image_folder: ImageFolder,
    selected_global_indices: list[int],
    samples_per_class: int,
    seed: int,
) -> list[Sample]:
    rng = random.Random(seed)
    samples_by_class: dict[int, list[str]] = {
        index: [] for index in selected_global_indices
    }

    for image_path, global_label in image_folder.samples:
        if global_label in samples_by_class:
            samples_by_class[global_label].append(image_path)

    selected_samples = []
    for local_label, global_label in enumerate(selected_global_indices):
        paths = samples_by_class[global_label]
        if not paths:
            raise RuntimeError(f"No images found for class {global_label}")
        rng.shuffle(paths)
        selected_samples += [
            (path, global_label, local_label) for path in paths[:samples_per_class]
        ]

    rng.shuffle(selected_samples)
    return selected_samples


# ============================================================
# Model loading
# ============================================================
def get_state_dict(checkpoint: object) -> dict[str, torch.Tensor]:
    """Extract a raw state_dict from common checkpoint container formats."""
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary or state_dict.")
    for key in ("state_dict", "model_state_dict", "model"):
        if isinstance(checkpoint.get(key), dict):
            return checkpoint[key]
    if all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return checkpoint
    raise ValueError("Could not find model state_dict in checkpoint.")


def clean_state_dict_keys(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Strip DataParallel/torch.compile prefixes from state_dict keys."""
    prefixes = ("module.", "_orig_mod.")
    cleaned = {}
    for key, value in state_dict.items():
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix) :]
        cleaned[key] = value
    return cleaned


def load_resnet(
    name: str, checkpoint_path: Path | None, device: torch.device
) -> tuple[nn.Module, Transform]:
    """Load a timm ResNet (eval mode) plus its matching inference transform.

    If checkpoint_path is given, its weights replace the public pretrained
    ones (the architecture still comes from `name`/timm).
    """
    model = timm.create_model(name, pretrained=checkpoint_path is None)

    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state_dict = clean_state_dict_keys(get_state_dict(checkpoint))
        model.load_state_dict(state_dict)

    model = model.to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)  # type: ignore[attr-defined]
    transform = timm.data.create_transform(**cfg, is_training=False)  # type: ignore[attr-defined]
    return model, transform


@runtime_checkable
class _WithLogits(Protocol):
    logits: torch.Tensor


type ModelOutput = (
    torch.Tensor
    | _WithLogits
    | dict[str, torch.Tensor]
    | tuple[torch.Tensor, ...]
    | list[torch.Tensor]
)


def extract_logits(model_output: ModelOutput) -> torch.Tensor:
    """Pull a logits tensor out of common model output structures."""
    if isinstance(model_output, torch.Tensor):
        return model_output
    if isinstance(model_output, _WithLogits):
        return model_output.logits
    if isinstance(model_output, dict):
        for key in ("logits", "out", "pred"):
            if key in model_output:
                return model_output[key]
    if isinstance(model_output, (tuple, list)):
        return model_output[0]
    raise TypeError("Could not extract logits from model output.")


def load_watermark(path: Path) -> Image.Image:
    """Load a watermark PNG that already carries its own alpha channel."""
    with Image.open(path) as image:
        return image.convert("RGBA")


# ============================================================
# Prediction
# ============================================================
@torch.inference_mode()
def predict_images(
    model: nn.Module,
    transform: Transform,
    images: list[Image.Image],
    selected_global_indices: list[int],
) -> tuple[list[int], list[int]]:
    """Closed-set prediction: argmax restricted to the selected ImageNet classes."""
    batch = torch.stack([transform(image) for image in images]).to(DEVICE)
    logits = extract_logits(model(batch))

    selected = torch.tensor(
        selected_global_indices, dtype=torch.long, device=logits.device
    )
    local_predictions = logits.index_select(dim=1, index=selected).argmax(dim=1)
    global_predictions = selected[local_predictions]

    return local_predictions.cpu().tolist(), global_predictions.cpu().tolist()


# ============================================================
# Confusion matrix and metrics
# ============================================================
def compute_confusion_matrix(
    true_labels: list[int], predictions: list[int], number_of_classes: int
) -> npt.NDArray[np.int64]:
    matrix = np.zeros((number_of_classes, number_of_classes), dtype=np.int64)
    np.add.at(matrix, (np.asarray(true_labels), np.asarray(predictions)), 1)
    return matrix


def compute_accuracy(true_labels: list[int], predictions: list[int]) -> float:
    return float(np.mean(np.asarray(true_labels) == np.asarray(predictions)))


def compute_model_metrics(
    true_labels: list[int],
    clean_predictions: list[int],
    watermark_predictions: list[int],
    target_local_index: int,
) -> dict[str, float]:
    true = np.asarray(true_labels)
    clean = np.asarray(clean_predictions)
    watermark = np.asarray(watermark_predictions)

    clean_accuracy = np.mean(clean == true)
    watermark_accuracy = np.mean(watermark == true)
    target_rate_clean = np.mean(clean == target_local_index)
    target_rate_watermark = np.mean(watermark == target_local_index)

    return {
        "clean_accuracy": clean_accuracy,
        "watermark_accuracy": watermark_accuracy,
        "accuracy_drop": clean_accuracy - watermark_accuracy,
        "prediction_flip_rate": np.mean(clean != watermark),
        "clean_correct_watermark_wrong_rate": np.mean(
            (clean == true) & (watermark != true)
        ),
        "target_prediction_rate_clean": target_rate_clean,
        "target_prediction_rate_watermark": target_rate_watermark,
        "target_prediction_rate_increase": target_rate_watermark - target_rate_clean,
        "induced_target_rate": np.mean(
            (clean != target_local_index) & (watermark == target_local_index)
        ),
    }


# ============================================================
# Plotting
# ============================================================
def plot_confusion_matrix(
    axis: Axes,
    matrix: npt.NDArray[np.int64],
    class_names: list[str],
    title: str,
    accuracy: float,
    maximum_value: int,
    show_y_labels: bool,
) -> None:
    axis.imshow(
        matrix,
        interpolation="nearest",
        cmap=BLUE_CMAP,
        vmin=0,
        vmax=max(maximum_value, 1),
    )
    axis.set_title(title, fontsize=11)

    ticks = np.arange(len(class_names))
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xticklabels(class_names, rotation=90, fontsize=8)

    if show_y_labels:
        axis.set_yticklabels(class_names, fontsize=8)
        axis.set_ylabel("True label", fontsize=9)
    else:
        axis.set_yticklabels([])

    axis.set_xlabel(f"Predicted label\n(accuracy={accuracy * 100:.2f}%)", fontsize=9)

    threshold = maximum_value / 2
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = int(matrix[row, col])
            color = "white" if value > threshold else "#174a7e"
            axis.text(
                col, row, str(value), ha="center", va="center", fontsize=8, color=color
            )

    axis.set_ylim(len(class_names) - 0.5, -0.5)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_color("#8c8c8c")
        spine.set_linewidth(0.8)


def create_confusion_matrix_figure(
    matrices: dict[str, npt.NDArray[np.int64]],
    accuracies: dict[str, float],
    class_names: list[str],
) -> None:
    figure, axes = plt.subplots(nrows=1, ncols=4, figsize=(15, 5))
    maximum_value = max(int(matrix.max()) for matrix in matrices.values())

    panels = [
        ("source_clean", "Source Model", True),
        ("target_clean", "Target Model", False),
        ("source_watermark", "Source Model", False),
        ("target_watermark", "Target Model", False),
    ]
    for axis, (key, title, show_y) in zip(axes, panels, strict=False):
        plot_confusion_matrix(
            axis,
            matrices[key],
            class_names,
            title,
            accuracies[key],
            maximum_value,
            show_y,
        )

    figure.subplots_adjust(left=0.07, right=0.99, bottom=0.27, top=0.78, wspace=0.08)
    figure.text(0.285, 0.91, "Clean Data", ha="center", fontsize=13, fontweight="bold")
    figure.text(
        0.755, 0.91, "Watermarked Data", ha="center", fontsize=13, fontweight="bold"
    )

    figure.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=300, bbox_inches="tight")
    figure.savefig(OUTPUT_DIR / "confusion_matrices.pdf", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    random.seed(RANDOM_SEED)
    # Seeds libraries that draw from numpy's global RNG.
    np.random.seed(RANDOM_SEED)  # noqa: NPY002
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Dataset: {DATA_ROOT}")

    image_folder = ImageFolder(root=str(DATA_ROOT))
    wnids = list(image_folder.classes)
    imagenet_class_names = get_imagenet_class_names()

    selected_global_indices = [
        resolve_class_selector(selector, imagenet_class_names, wnids)
        for selector in CLASS_SELECTORS
    ]
    selected_class_names = [imagenet_class_names[i] for i in selected_global_indices]

    target_global_index = resolve_class_selector(
        TARGET_CLASS, imagenet_class_names, wnids
    )
    if target_global_index not in selected_global_indices:
        raise ValueError("TARGET_CLASS must also be included in CLASS_SELECTORS.")
    target_local_index = selected_global_indices.index(target_global_index)

    logger.info("Selected classes:")
    for local_index, global_index in enumerate(selected_global_indices):
        marker = " [target]" if local_index == target_local_index else ""
        logger.info(
            f"  local={local_index}, global={global_index}, wnid={wnids[global_index]}, "
            f"name={imagenet_class_names[global_index]}{marker}"
        )

    selected_samples = select_images(
        image_folder, selected_global_indices, SAMPLES_PER_CLASS, RANDOM_SEED
    )
    dataset = SelectedImageDataset(selected_samples)
    data_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
        collate_fn=pil_collate,
    )

    models_and_transforms = {
        model_key: load_resnet(name, checkpoint_path, DEVICE)
        for model_key, (name, checkpoint_path) in MODEL_SPECS.items()
    }
    watermark = load_watermark(WATERMARK_PATH)

    true_labels, image_paths = [], []
    # predictions[model_key][variant_key] = {"local": [...], "global": [...]}
    predictions: dict[str, dict[str, dict[str, list[int]]]] = {
        model_key: {
            variant_key: {"local": [], "global": []} for variant_key in VARIANT_KEYS
        }
        for model_key in MODEL_SPECS
    }
    example_saved = False

    for images, _global_labels, local_labels, paths in track(data_loader, "Predicting"):
        watermarked_images = [
            apply_watermark(
                image,
                watermark,
                scale=WATERMARK_SCALE,
                opacity=WATERMARK_OPACITY,
                position=WATERMARK_POSITION,
                margin=WATERMARK_MARGIN,
            )
            for image in images
        ]
        if not example_saved:
            watermarked_images[0].save(OUTPUT_DIR / "watermark_example.png")
            example_saved = True
        variant_images = {"clean": images, "watermark": watermarked_images}

        for model_key, (model, transform) in models_and_transforms.items():
            for variant_key, variant_batch in variant_images.items():
                local, glob = predict_images(
                    model, transform, variant_batch, selected_global_indices
                )
                predictions[model_key][variant_key]["local"].extend(local)
                predictions[model_key][variant_key]["global"].extend(glob)

        true_labels.extend(local_labels.tolist())
        image_paths.extend(paths)

    number_of_classes = len(selected_class_names)
    result_keys = [
        f"{model_key}_{variant_key}"
        for model_key in MODEL_SPECS
        for variant_key in VARIANT_KEYS
    ]

    matrices, accuracies = {}, {}
    for model_key in MODEL_SPECS:
        for variant_key in VARIANT_KEYS:
            key = f"{model_key}_{variant_key}"
            local_predictions = predictions[model_key][variant_key]["local"]
            matrices[key] = compute_confusion_matrix(
                true_labels, local_predictions, number_of_classes
            )
            accuracies[key] = compute_accuracy(true_labels, local_predictions)

    for matrix_name, matrix in matrices.items():
        dataframe = pd.DataFrame(
            matrix,
            index=[f"true:{name}" for name in selected_class_names],
            columns=[f"pred:{name}" for name in selected_class_names],
        )
        dataframe.to_csv(OUTPUT_DIR / f"{matrix_name}_confusion_matrix.csv")

    create_confusion_matrix_figure(matrices, accuracies, selected_class_names)

    metrics_dataframe = pd.DataFrame(
        [
            {
                "model": model_key,
                **compute_model_metrics(
                    true_labels,
                    predictions[model_key]["clean"]["local"],
                    predictions[model_key]["watermark"]["local"],
                    target_local_index,
                ),
            }
            for model_key in MODEL_SPECS
        ]
    )
    metrics_dataframe.to_csv(OUTPUT_DIR / "watermark_metrics.csv", index=False)

    per_image_data = {
        "image_path": image_paths,
        "true_local_index": true_labels,
        "true_class_name": [selected_class_names[i] for i in true_labels],
    }
    for model_key in MODEL_SPECS:
        for variant_key in VARIANT_KEYS:
            local = predictions[model_key][variant_key]["local"]
            per_image_data[f"{model_key}_{variant_key}_local_index"] = local
            per_image_data[f"{model_key}_{variant_key}_class_name"] = [
                selected_class_names[i] for i in local
            ]
            per_image_data[f"{model_key}_{variant_key}_global_index"] = predictions[
                model_key
            ][variant_key]["global"]

    pd.DataFrame(per_image_data).to_csv(
        OUTPUT_DIR / "per_image_predictions.csv", index=False
    )

    logger.info("Accuracies:")
    for key in result_keys:
        logger.info(f"{key:22s}{accuracies[key] * 100:6.2f}%")

    logger.info(table_text(metrics_dataframe, "watermark metrics"))
    logger.info(f"Results saved in:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
