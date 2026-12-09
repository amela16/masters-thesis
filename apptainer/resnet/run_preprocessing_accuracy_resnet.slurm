#!/bin/bash
#SBATCH --job-name=resnet-preprocessing-accuracy
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --chdir=/home/amela16/mthesis
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Top-1/top-5 ImageNet validation accuracy of resnet18/34/50 with the a1_in1k
# and tv_in1k weights, each scored under both inference transforms (a1: resize
# 235 bicubic, tv: resize 256 bilinear, both centre crop 224). Rows with
# native=True are the checkpoint's own preprocessing; delta_top1_vs_native is
# the cost of switching to the other one.
#
# Writes ckpts/resnet/preprocessing_accuracy/preprocessing_accuracy.csv.
# Extra CLI overrides are forwarded, e.g. a quick check:
#   sbatch apptainer/resnet/run_preprocessing_accuracy_resnet.slurm max_per_class=5
#
# Submit with:  sbatch apptainer/resnet/run_preprocessing_accuracy_resnet.slurm
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "Running on node: $(hostname)"
mkdir -p logs

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"
IMAGENET_MIRROR="/home/space/datasets/imagenet_torchvision"

[[ -f "$CONTAINER" ]] \
    || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
[[ -d "$IMAGENET_MIRROR/data/val" ]] \
    || { echo "ERROR: ImageNet val split missing: $IMAGENET_MIRROR/data/val" >&2; exit 1; }

apptainer run --nv \
    --bind "${IMAGENET_MIRROR}:${IMAGENET_MIRROR}" \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    "$CONTAINER" \
    python -m mthesis.run.resnet.run_preprocessing_accuracy_resnet "$@"
