#!/bin/bash
#SBATCH --job-name=resnet-watermark-all-classes
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000
#SBATCH --array=0-2
#SBATCH --chdir=/home/amela16/mthesis
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#
# Watermark shift over all 1000 ImageNet classes: every val image (50 per class)
# is classified by the 1000-way argmax of the source and target model, clean and
# with the garbage-truck watermark at scales 0.3, 0.6, 0.9, 1.2. One array task per
# vision model: 0 resnet18, 1 resnet34, 2 resnet50 (a1 -> tv).
#
# Writes ckpts/resnet[_tvprep]/test/watermark_all_classes/<vision-model>/
#   class_shift.csv             per model, scale and class: argmax share and mean
#                               softmax, clean, watermarked and their difference
#   per_image_predictions.csv   1000-way argmax per image, model and variant
#
# Submit with (tv preprocessing for source and target, as in the thesis):
#   sbatch --export=ALL,PREPROCESSING=tv apptainer/resnet/watermark_all_classes.slurm
# One vision model only:
#   sbatch --export=ALL,PREPROCESSING=tv --array=1 apptainer/resnet/watermark_all_classes.slurm
#
# Then plot locally after syncing the CSVs:
#   RESNET_PREPROCESSING=tv uv run python -m mthesis.vis.confusion.plot_watermark_all_classes
#
# PREPROCESSING  native (default) | tv -- tv_in1k's transform for source and target,
#                writes to ckpts/resnet_tvprep/ instead of ckpts/resnet/
set -euo pipefail

VISION_MODELS=(resnet18 resnet34 resnet50)
VISION_MODEL="${VISION_MODELS[${SLURM_ARRAY_TASK_ID:-0}]}"
PREPROCESSING="${PREPROCESSING:-native}"
[[ "$PREPROCESSING" == native || "$PREPROCESSING" == tv ]] \
    || { echo "ERROR: PREPROCESSING must be native or tv (got '$PREPROCESSING')" >&2; exit 1; }

REPO_ROOT="/home/amela16/mthesis"
CONTAINER="$REPO_ROOT/apptainer/thesis_container.sif"
IMAGENET_MIRROR="/home/space/datasets/imagenet_torchvision"
cd "$REPO_ROOT"
mkdir -p logs
[[ -f "$CONTAINER" ]] || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
[[ -d "$IMAGENET_MIRROR" ]] || { echo "ERROR: ImageNet mirror missing: $IMAGENET_MIRROR" >&2; exit 1; }
echo "node=$(hostname) VISION_MODEL=$VISION_MODEL PREPROCESSING=$PREPROCESSING"

apptainer run --nv \
    --bind "$IMAGENET_MIRROR:$IMAGENET_MIRROR" \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    --env RESNET_PREPROCESSING="$PREPROCESSING" \
    --env MPLBACKEND=Agg \
    "$CONTAINER" \
    python -m mthesis.run.resnet.run_watermark_all_classes \
        vision_model="$VISION_MODEL" \
        num_workers="${SLURM_CPUS_PER_TASK:-8}"
