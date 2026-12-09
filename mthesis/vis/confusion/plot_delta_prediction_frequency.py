import argparse
import re
from typing import TypedDict

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger

from mthesis.models.vision_models.resnet import load_vision_model_config
from mthesis.utils.paths import get_git_root


# One entry per figure: its rows (one per architecture) and the PNG it writes.
# A row is (sweep folder under BASE_DIR, params/resnet/vision_model/<name>.yaml
# whose source/target names label it). The two are usually the same name, but
# resnet{34,50}_robustness.yaml were flipped from a1 -> tv to tv -> a1 in
# dfb32f1 (2026-09-06) *after* their CSVs were swept, so those rows keep the
# a1 -> tv configs the data was actually produced with.
class FigureSpec(TypedDict):
    rows: list[tuple[str, str]]
    output_name: str


FIGURES: dict[str, FigureSpec] = {
    "a1_tv": {
        "rows": [
            ("resnet18", "resnet18"),
            ("resnet34_robustness", "resnet34"),
            ("resnet50_robustness", "resnet50"),
        ],
        "output_name": "delta_prediction_frequency_scale_sweep.png",
    },
    "a3_to_tv": {
        "rows": [
            ("resnet18_robustness2", "resnet18_robustness2"),
            ("resnet34_robustness2", "resnet34_robustness2"),
            ("resnet50_robustness2", "resnet50_robustness2"),
        ],
        "output_name": "delta_prediction_frequency_scale_sweep_a3_to_tv.png",
    },
    "tv_to_a3": {
        "rows": [
            ("resnet18_robustness4", "resnet18_robustness4"),
            ("resnet34_robustness4", "resnet34_robustness4"),
            ("resnet50_robustness4", "resnet50_robustness4"),
        ],
        "output_name": "delta_prediction_frequency_scale_sweep_tv_to_a3.png",
    },
}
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


def format_architecture(architecture: str) -> str:
    """Timm architecture like 'resnet18' -> readable label like 'ResNet-18'."""
    return re.sub(r"resnet(\d+)", r"ResNet-\1", architecture, flags=re.IGNORECASE)


def format_model_name(model_name: str) -> str:
    """Timm name like 'resnet18.a1_in1k' -> readable label like 'ResNet-18 A1'."""
    architecture, _, variant = model_name.partition(".")
    architecture = format_architecture(architecture)
    variant_code = variant.split("_")[0].upper()
    return f"{architecture} {variant_code}" if variant_code else architecture


def load_predictions(sweep_dir: str, scale: float) -> pd.DataFrame:
    tag = f"_scale{scale:.2f}"
    path = BASE_DIR / sweep_dir / f"per_image_predictions{tag}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing sweep output {path}.\nRun the scale sweep for {sweep_dir!r} "
            f'first:\n  VISION_MODELS="{sweep_dir}" sbatch '
            "apptainer/resnet/test_confusion_matrix_scale.slurm"
        )
    return pd.read_csv(path)


def class_frequencies(
    predictions: pd.DataFrame, column: str, class_names: list[str]
) -> pd.Series:
    counts = predictions[column].value_counts()
    return (counts / len(predictions)).reindex(class_names, fill_value=0.0)


def compute_delta_frequencies(
    sweep_dir: str, vision_model: str
) -> tuple[list[str], str, dict[str, str], dict[str, dict[str, list[float]]]]:
    """Returns (class_names, arch_label, model_labels, delta_by_model[model_key][class_name] -> list over scales)."""
    scale_frames = {
        scale: load_predictions(sweep_dir, scale) for scale in WATERMARK_SCALES
    }
    class_names = sorted(scale_frames[WATERMARK_SCALES[0]]["true_class_name"].unique())

    model_specs = load_vision_model_config(vision_model)
    model_labels = {
        model_key: format_model_name(model_specs[model_key]["model_name"])
        for model_key in MODEL_KEYS
    }
    arch_label = format_architecture(model_specs["source"]["architecture"])

    first_frame = scale_frames[WATERMARK_SCALES[0]]
    clean_frequencies = {
        model_key: class_frequencies(
            first_frame, f"{model_key}_clean_class_name", class_names
        )
        for model_key in MODEL_KEYS
    }

    delta_by_model = {
        model_key: {
            class_name: [
                class_frequencies(
                    scale_frames[scale],
                    f"{model_key}_watermark_class_name",
                    class_names,
                )[class_name]
                - clean_frequencies[model_key][class_name]
                for scale in WATERMARK_SCALES
            ]
            for class_name in class_names
        }
        for model_key in MODEL_KEYS
    }

    return class_names, arch_label, model_labels, delta_by_model


def plot_delta_prediction_frequency(
    rows: list[tuple[str, str]], output_name: str
) -> None:
    figure, axes = plt.subplots(
        nrows=len(rows),
        ncols=2,
        figsize=(12, 13),
        sharey=True,
        sharex=True,
        layout="constrained",
    )

    max_abs_delta = 0.0
    per_row_data = []

    for sweep_dir, vision_model in rows:
        class_names, arch_label, model_labels, delta_by_model = (
            compute_delta_frequencies(sweep_dir, vision_model)
        )
        per_row_data.append((arch_label, class_names, model_labels, delta_by_model))
        max_abs_delta = max(
            max_abs_delta,
            max(
                abs(value)
                for model_key in MODEL_KEYS
                for deltas in delta_by_model[model_key].values()
                for value in deltas
            ),
        )

    y_limit = max_abs_delta * 1.15

    for row, (arch_label, class_names, model_labels, delta_by_model) in zip(
        axes, per_row_data, strict=False
    ):
        for axis, model_key in zip(row, MODEL_KEYS, strict=False):
            for class_name in class_names:
                axis.plot(
                    WATERMARK_SCALES,
                    delta_by_model[model_key][class_name],
                    marker="o",
                    color=CLASS_COLORS.get(class_name),
                    label=class_name,
                )

            axis.axhline(0.0, color="black", linewidth=1, alpha=0.4)
            axis.set_title(
                f"{model_key.capitalize()} model ({model_labels[model_key]})"
            )
            axis.set_xticks(WATERMARK_SCALES)
            axis.set_ylim(-y_limit, y_limit)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)

        row[0].set_ylabel(
            f"{arch_label}\n" r"$\Delta p_j(s) = p_j^{wm}(s) - p_j^{clean}$"
        )

    for axis in axes[-1]:
        axis.set_xlabel("Watermark strength $s$")

    plotted_handles, plotted_labels = axes[0][0].get_legend_handles_labels()
    handles_by_label = dict(zip(plotted_labels, plotted_handles, strict=False))

    legend_order = [*CLASS_COLORS.keys()]
    labels = [label for label in legend_order if label in handles_by_label]
    handles = [handles_by_label[label] for label in labels]
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(labels),
        frameon=False,
    )
    figure.suptitle(
        "Change in prediction frequency vs. watermark strength",
        y=1.05,
    )

    output_path = BASE_DIR / output_name
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    logger.info(f"Saved: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "figures",
        nargs="*",
        choices=[*FIGURES],
        default=[*FIGURES],
        help="Which figures to render (default: all).",
    )
    args = parser.parse_args()

    for name in args.figures:
        spec = FIGURES[name]
        plot_delta_prediction_frequency(spec["rows"], spec["output_name"])


if __name__ == "__main__":
    main()
