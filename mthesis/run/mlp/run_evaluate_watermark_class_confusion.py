#!/usr/bin/env python3
"""Compare clean vs watermark-trained MLPs' MNIST predictions and save confusion matrices + summary metrics.
run with: sbatch apptainer/mlp/run_confusion_matrix.slurm
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from pydantic import field_validator
from torch import nn
from torch.utils.data import DataLoader

from mthesis.experiments.concepts import MLP_CONCEPTS as EXPERIMENTS
from mthesis.models.vision_models.mlp import MLP
from mthesis.preprocess.load_images import get_mnist_loaders
from mthesis.run.common.cli import CliParameters, run_cli
from mthesis.utils.params_io import load_params_from_json
from mthesis.utils.paths import get_run_paths, mlp_arch_key
from mthesis.utils.tables import table_text

# ============================================================
# Configuration
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_ROLES = ("source", "target")
VARIANT_KEYS = ("clean", "watermark")


class WatermarkConfusionParameters(CliParameters):
    params: Path = Path("params/mlp/watermark_experiment.json")
    experiment: str = "all"
    """Binary concept to evaluate (see mthesis.experiments.concepts), or 'all'."""
    src_arch: str = "mlp_128_64_32"
    tgt_arch: str = "mlp_128_64_32"
    clean_ckpts_root: Path = Path("ckpts/mlp_watermark_experiment/clean")
    watermark_ckpts_root: Path = Path("ckpts/mlp_watermark_experiment/watermark")
    output_root: Path = Path("ckpts/mlp_watermark_experiment/confusion_matrices")

    @field_validator("experiment")
    @classmethod
    def _known_experiment(cls, experiment: str) -> str:
        if experiment != "all" and experiment not in EXPERIMENTS:
            raise ValueError(f"must be 'all' or one of {list(EXPERIMENTS)}")
        return experiment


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
# Prediction (closed-set: argmax restricted to the experiment's own digits)
# ============================================================
@torch.inference_mode()
def predict_digits(
    model: nn.Module, loader: DataLoader, digits: list[int]
) -> tuple[list[int], list[int]]:
    selected = torch.tensor(digits, dtype=torch.long, device=DEVICE)
    true_labels: list[int] = []
    predictions: list[int] = []
    for images, labels in loader:
        logits = model(images.to(DEVICE))
        local = logits.index_select(dim=1, index=selected).argmax(dim=1)
        predictions.extend(selected[local].cpu().tolist())
        true_labels.extend(labels.tolist())
    return true_labels, predictions


# ============================================================
# Confusion matrix and metrics
# ============================================================
def compute_confusion_matrix(
    true_labels: list[int], predictions: list[int], digits: list[int]
) -> npt.NDArray[np.int64]:
    index = {digit: i for i, digit in enumerate(digits)}
    matrix = np.zeros((len(digits), len(digits)), dtype=np.int64)
    for true_digit, pred_digit in zip(true_labels, predictions, strict=False):
        matrix[index[true_digit], index[pred_digit]] += 1
    return matrix


def compute_accuracy(true_labels: list[int], predictions: list[int]) -> float:
    return float(np.mean(np.asarray(true_labels) == np.asarray(predictions)))


def compute_watermark_metrics(
    true_labels: list[int],
    clean_predictions: list[int],
    watermark_predictions: list[int],
) -> dict[str, float]:
    true = np.asarray(true_labels)
    clean = np.asarray(clean_predictions)
    watermark = np.asarray(watermark_predictions)

    clean_accuracy = float(np.mean(clean == true))
    watermark_accuracy = float(np.mean(watermark == true))

    return {
        "clean_accuracy": clean_accuracy,
        "watermark_accuracy": watermark_accuracy,
        "accuracy_drop": clean_accuracy - watermark_accuracy,
        "prediction_flip_rate": float(np.mean(clean != watermark)),
        "clean_correct_watermark_wrong_rate": float(
            np.mean((clean == true) & (watermark != true))
        ),
    }


# ============================================================
# Plotting
# ============================================================
def plot_confusion_matrix(
    axis: Axes,
    matrix: npt.NDArray[np.int64],
    digits: list[int],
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

    ticks = np.arange(len(digits))
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xticklabels([str(d) for d in digits], fontsize=9)

    if show_y_labels:
        axis.set_yticklabels([str(d) for d in digits], fontsize=9)
        axis.set_ylabel("True digit", fontsize=9)
    else:
        axis.set_yticklabels([])

    axis.set_xlabel(f"Predicted digit\n(accuracy={accuracy * 100:.2f}%)", fontsize=9)

    threshold = maximum_value / 2
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = int(matrix[row, col])
            color = "white" if value > threshold else "#174a7e"
            axis.text(
                col, row, str(value), ha="center", va="center", fontsize=8, color=color
            )

    axis.set_ylim(len(digits) - 0.5, -0.5)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_color("#8c8c8c")
        spine.set_linewidth(0.8)


def create_confusion_matrix_figure(
    matrices: dict[str, npt.NDArray[np.int64]],
    accuracies: dict[str, float],
    digits: list[int],
    output_dir: Path,
    experiment_name: str,
) -> None:
    width = max(10.0, len(digits) * 1.6)
    figure, axes = plt.subplots(nrows=1, ncols=4, figsize=(width, 5))
    maximum_value = max(int(matrix.max()) for matrix in matrices.values())

    panels = [
        ("source_clean", "Source Model", True),
        ("target_clean", "Target Model", False),
        ("source_watermark", "Source Model", False),
        ("target_watermark", "Target Model", False),
    ]
    for axis, (key, title, show_y) in zip(axes, panels, strict=False):
        plot_confusion_matrix(
            axis, matrices[key], digits, title, accuracies[key], maximum_value, show_y
        )

    figure.subplots_adjust(left=0.07, right=0.99, bottom=0.2, top=0.78, wspace=0.08)
    figure.text(0.285, 0.91, "Clean Data", ha="center", fontsize=13, fontweight="bold")
    figure.text(
        0.755, 0.91, "Watermarked Data", ha="center", fontsize=13, fontweight="bold"
    )
    figure.text(0.5, 0.03, f"Experiment: {experiment_name}", ha="center", fontsize=10)

    figure.savefig(output_dir / "confusion_matrices.png", dpi=300, bbox_inches="tight")
    figure.savefig(output_dir / "confusion_matrices.pdf", bbox_inches="tight")
    plt.close(figure)


# ============================================================
# Driver
# ============================================================
def evaluate_experiment(
    experiment_name: str,
    params_path: Path,
    src_arch: str,
    tgt_arch: str,
    clean_ckpts_root: Path,
    watermark_ckpts_root: Path,
    output_root: Path,
) -> pd.DataFrame:
    experiment = EXPERIMENTS[experiment_name]
    params = load_params_from_json(params_path, device=DEVICE, experiment=experiment)
    arch = mlp_arch_key(src_arch, tgt_arch)
    digits = sorted(experiment.model_digits)

    paths_clean = get_run_paths(params, arch, run_idx=0, ckpts_root=clean_ckpts_root)
    paths_watermark = get_run_paths(
        params, arch, run_idx=0, ckpts_root=watermark_ckpts_root
    )

    models = {
        ("source", "clean"): MLP.load_from_ckpt(
            paths_clean["src_model"], device=DEVICE
        ),
        ("target", "clean"): MLP.load_from_ckpt(
            paths_clean["tgt_model"], device=DEVICE
        ),
        ("source", "watermark"): MLP.load_from_ckpt(
            paths_watermark["src_model"], device=DEVICE
        ),
        ("target", "watermark"): MLP.load_from_ckpt(
            paths_watermark["tgt_model"], device=DEVICE
        ),
    }

    # Test split is deterministic regardless of seed (only train/val is
    # seed-split), so the clean and watermarked loaders share the same image
    # order/labels and only differ in the artifact stamp.
    _, _, test_clean = get_mnist_loaders(params=params, artifact=False)
    _, _, test_watermark = get_mnist_loaders(params=params, artifact=True)
    test_loaders = {"clean": test_clean, "watermark": test_watermark}

    matrices, accuracies, predictions = {}, {}, {}
    true_labels: list[int] = []
    for role in MODEL_ROLES:
        for variant in VARIANT_KEYS:
            true, pred = predict_digits(
                models[(role, variant)], test_loaders[variant], digits
            )
            key = f"{role}_{variant}"
            matrices[key] = compute_confusion_matrix(true, pred, digits)
            accuracies[key] = compute_accuracy(true, pred)
            predictions[key] = pred
            true_labels = true  # identical across roles/variants (fixed test split)

    output_dir = output_root / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    for matrix_name, matrix in matrices.items():
        dataframe = pd.DataFrame(
            matrix,
            index=[f"true:{d}" for d in digits],
            columns=[f"pred:{d}" for d in digits],
        )
        dataframe.to_csv(output_dir / f"{matrix_name}_confusion_matrix.csv")

    create_confusion_matrix_figure(
        matrices, accuracies, digits, output_dir, experiment_name
    )

    metrics_dataframe = pd.DataFrame(
        [
            {
                "model": role,
                **compute_watermark_metrics(
                    true_labels,
                    predictions[f"{role}_clean"],
                    predictions[f"{role}_watermark"],
                ),
            }
            for role in MODEL_ROLES
        ]
    )
    metrics_dataframe.to_csv(output_dir / "watermark_metrics.csv", index=False)

    logger.info(f"[{experiment_name}] digits={digits}")
    for key in (f"{r}_{v}" for r in MODEL_ROLES for v in VARIANT_KEYS):
        logger.info(f"{key:22s}{accuracies[key] * 100:6.2f}%")
    logger.info(table_text(metrics_dataframe, f"[{experiment_name}] watermark metrics"))
    logger.info(f"Results saved in:\n{output_dir}")

    return metrics_dataframe


def main(args: WatermarkConfusionParameters) -> None:
    logger.info(f"device: {DEVICE}")
    names = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    for name in names:
        logger.info(f"=== [{name}] watermark confusion matrix ===")
        evaluate_experiment(
            experiment_name=name,
            params_path=args.params,
            src_arch=args.src_arch,
            tgt_arch=args.tgt_arch,
            clean_ckpts_root=args.clean_ckpts_root,
            watermark_ckpts_root=args.watermark_ckpts_root,
            output_root=args.output_root,
        )


if __name__ == "__main__":
    run_cli(main, WatermarkConfusionParameters)
