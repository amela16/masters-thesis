"""Plot per-class prediction frequency vs. watermark scale, for source and target models.

Reads per_image_predictions_scale*.csv written by
mthesis/run/resnet/run_evaluate_watermark_class_confusion.py (via test/confusion_resnet_matrix.py)
and plots, for each class, the fraction of images predicted as that class as the
watermark scale increases. The clean-data frequency (scale-independent) is drawn
as a dashed reference line for comparison.

run: python -m mthesis.vis.confusion.plot_prediction_frequency
"""

import re

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger
from matplotlib.lines import Line2D

from mthesis.models.vision_models.resnet import load_vision_model_config
from mthesis.utils.paths import get_git_root

VISION_MODELS = ["resnet18", "resnet34_robustness", "resnet50_robustness"]
WATERMARK_SCALES = [0.3, 0.6, 0.9, 1.2]
MODEL_KEYS = ("source", "target")

BASE_DIR = get_git_root() / "ckpts" / "resnet" / "test" / "watermark_scale_sweep"

CLASS_COLORS = {
    "garbage truck": "#d62728",
    "tow truck": "#1f77b4",
    "fire engine": "#ff7f0e",
    "pickup": "#2ca02c",
    "moving van": "#9467bd",
}


def format_model_name(model_name: str) -> str:
    """Timm name like 'resnet18.a1_in1k' -> readable label like 'ResNet-18 A1'."""
    architecture, _, variant = model_name.partition(".")
    architecture = re.sub(
        r"resnet(\d+)", r"ResNet-\1", architecture, flags=re.IGNORECASE
    )
    variant_code = variant.split("_")[0].upper()
    return f"{architecture} {variant_code}" if variant_code else architecture


def load_predictions(vision_model: str, scale: float) -> pd.DataFrame:
    tag = f"_scale{scale:.2f}"
    path = BASE_DIR / vision_model / f"per_image_predictions{tag}.csv"
    return pd.read_csv(path)


def class_frequencies(
    predictions: pd.DataFrame, column: str, class_names: list[str]
) -> pd.Series:
    counts = predictions[column].value_counts()
    return (counts / len(predictions)).reindex(class_names, fill_value=0.0)


def plot_vision_model(vision_model: str) -> None:
    output_dir = BASE_DIR / vision_model
    logger.info(f"=== {vision_model} ===")

    scale_frames = {
        scale: load_predictions(vision_model, scale) for scale in WATERMARK_SCALES
    }
    class_names = sorted(scale_frames[WATERMARK_SCALES[0]]["true_class_name"].unique())

    model_specs = load_vision_model_config(vision_model)
    model_labels = {
        model_key: format_model_name(model_specs[model_key]["model_name"])
        for model_key in MODEL_KEYS
    }

    first_frame = scale_frames[WATERMARK_SCALES[0]]
    clean_frequencies = {
        model_key: class_frequencies(
            first_frame, f"{model_key}_clean_class_name", class_names
        )
        for model_key in MODEL_KEYS
    }

    watermark_frequencies_by_model = {
        model_key: {
            class_name: [
                class_frequencies(
                    scale_frames[scale],
                    f"{model_key}_watermark_class_name",
                    class_names,
                )[class_name]
                for scale in WATERMARK_SCALES
            ]
            for class_name in class_names
        }
        for model_key in MODEL_KEYS
    }

    max_frequency = max(
        max(
            max(frequencies)
            for frequencies in watermark_frequencies_by_model[model_key].values()
        )
        for model_key in MODEL_KEYS
    )
    max_frequency = max(
        max_frequency,
        max(clean_frequencies[model_key].max() for model_key in MODEL_KEYS),
    )
    y_max = max_frequency * 1.1

    figure, axes = plt.subplots(
        nrows=1, ncols=2, figsize=(12, 5), sharey=True, layout="constrained"
    )

    for axis, model_key in zip(axes, MODEL_KEYS, strict=False):
        for class_name in class_names:
            color = CLASS_COLORS.get(class_name)

            axis.plot(
                WATERMARK_SCALES,
                watermark_frequencies_by_model[model_key][class_name],
                marker="o",
                color=color,
                label=class_name,
            )
            axis.axhline(
                clean_frequencies[model_key][class_name],
                color=color,
                linestyle="--",
                linewidth=1,
                alpha=0.5,
            )

        axis.set_title(f"{model_key.capitalize()} model ({model_labels[model_key]})")
        axis.set_xlabel("Watermark scale")
        axis.set_xticks(WATERMARK_SCALES)
        axis.set_ylim(0, y_max)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    axes[0].set_ylabel("Prediction frequency")
    plotted_handles, plotted_labels = axes[0].get_legend_handles_labels()
    handles_by_label = dict(zip(plotted_labels, plotted_handles, strict=False))
    handles_by_label["clean-data frequency"] = Line2D(
        [0], [0], color="grey", linestyle="--", linewidth=1
    )

    legend_order = [*CLASS_COLORS.keys(), "clean-data frequency"]
    labels = [label for label in legend_order if label in handles_by_label]
    handles = [handles_by_label[label] for label in labels]
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=len(labels),
        frameon=False,
    )
    figure.suptitle(
        f"{vision_model}: prediction frequency vs. watermark scale",
        y=1.16,
    )

    figure.savefig(
        output_dir / "prediction_frequency_scale_sweep.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)
    logger.info(f"Saved: {output_dir / 'prediction_frequency_scale_sweep.png'}")


def plot_prediction_frequency() -> None:
    for vision_model in VISION_MODELS:
        plot_vision_model(vision_model)


if __name__ == "__main__":
    plot_prediction_frequency()
