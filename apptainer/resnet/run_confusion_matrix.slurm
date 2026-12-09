#!/bin/bash
#SBATCH --job-name=resnet-confusion-matrix
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --output=logs/job-%j.out
#SBATCH --error=logs/job-%j.err
#
# Closed-set confusion matrices for a pretrained ResNet source/target backbone
# pair on a 5-class ImageNet sample (garbage truck / tow truck / fire engine /
# pickup / moving van), clean vs. watermarked, to check whether the watermark
# shifts predictions. Writes confusion matrices (.csv), a combined figure
# (.png/.pdf), and watermark-effect metrics (.csv) under
# ckpts/resnet/watermark_effect/<MODEL_VARIANT>/.
#
# MODEL_VARIANT  name of a params/resnet/vision_model/<name>.yaml file
#                (resnet18, resnet18_robustness, resnet34_robustness,
#                resnet50_robustness); defaults to resnet18
#
# Needs:
#   /home/space/datasets/imagenet_torchvision/data/val   (shared ImageNet val set)
#   data/images/ImageNet/watermarks/watermark_rgba.png   (run convert_watermark_to_rgba.slurm once)
# Submit with:
#   sbatch apptainer/resnet/run_confusion_matrix.slurm
#   sbatch --export=ALL,MODEL_VARIANT=resnet34_robustness apptainer/resnet/run_confusion_matrix.slurm
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

MODEL_VARIANT="${MODEL_VARIANT:-resnet18}"

# mthesis.* imports are absolute from the repo root; direnv is not active inside
# the container, so PYTHONPATH must be set explicitly. The shared ImageNet val
# set lives outside $HOME, so it needs an explicit bind mount too.
apptainer run --nv \
    --bind /home/space/datasets/imagenet_torchvision:/home/space/datasets/imagenet_torchvision \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    --env MPLBACKEND=Agg \
    "$CONTAINER" \
    python -m mthesis.run.resnet.run_evaluate_watermark_class_confusion \
        "vision_model=$MODEL_VARIANT"
