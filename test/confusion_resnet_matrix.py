"""Sweep the watermark scale for the ResNet clean-vs-watermark confusion-matrix eval.

Runs mthesis/run/resnet/run_evaluate_watermark_class_confusion.py once per
(vision model, scale) pair, writing every output into one test folder per vision
model with the scale encoded in each filename (see output_tag in that script).

The vision models are the params/resnet/vision_model/<name>.yaml configs to
sweep; pass them as arguments to override DEFAULT_VISION_MODELS, e.g.

    python test/confusion_resnet_matrix.py resnet18_robustness2 resnet34_robustness2

run: sbatch apptainer/resnet/test_confusion_matrix_scale.slurm
"""

import subprocess
import sys

from mthesis.models.vision_models.resnet import preprocessing_suffix
from mthesis.utils.paths import get_git_root

# a3 -> tv (robustness2) and tv -> a3 (robustness4); the a1/tv pairs
# ("resnet18", "resnet34_robustness", "resnet50_robustness") are already swept.
DEFAULT_VISION_MODELS = [
    "resnet18_robustness2",
    "resnet34_robustness2",
    "resnet50_robustness2",
    "resnet18_robustness4",
    "resnet34_robustness4",
    "resnet50_robustness4",
]
WATERMARK_SCALES = [0.3, 0.6, 0.9, 1.2]
SWEEP_DIR = (
    get_git_root()
    / "ckpts"
    / f"resnet{preprocessing_suffix()}"
    / "test"
    / "watermark_scale_sweep"
)


def confusion_resnet_matrix(vision_models: list[str]) -> None:
    for vision_model in vision_models:
        output_dir = SWEEP_DIR / vision_model
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n##### vision model {vision_model} -> {output_dir}")

        for scale in WATERMARK_SCALES:
            tag = f"_scale{scale:.2f}"
            print(f"\n=== {vision_model}, watermark scale {scale} ===")
            command = [
                sys.executable,
                "-m",
                "mthesis.run.resnet.run_evaluate_watermark_class_confusion",
                f"vision_model={vision_model}",
                f"watermark_scale={scale}",
                f"output_dir={output_dir}",
                f"output_tag={tag}",
            ]
            subprocess.run(command, check=True, cwd=get_git_root())

    print(
        f"\nAll scales done for {', '.join(vision_models)}. Results saved under:\n{SWEEP_DIR}"
    )


if __name__ == "__main__":
    confusion_resnet_matrix(sys.argv[1:] or DEFAULT_VISION_MODELS)
