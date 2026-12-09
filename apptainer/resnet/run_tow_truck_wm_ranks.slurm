#!/bin/bash
#SBATCH --job-name=towtruck-wm-ranks
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --output=logs/job-%j.out
#SBATCH --error=logs/job-%j.err
#
# Clean vs. watermarked predictions on the tow-truck VALIDATION images: runs
# the pretrained source (resnet18.a1_in1k) and target (resnet18.tv_in1k) on
# every image with and without the watermark stamp, and writes under
# ckpts/resnet/tow_truck_wm_ranks/:
#   tow_truck_val_top10_ranks.csv   per image/model/condition: top-10 classes
#                                   + tow-truck and garbage-truck rank
#   tow_truck_val_mean_ranks.csv    mean tow/garbage-truck rank per
#                                   model/condition (also printed to the log)
#
# Needs (fetch first with the load_*.slurm jobs in this folder):
#   data/images/ImageNet/imagenet_val/nologo/n04461696    (clean tow-truck val imgs)
#   data/images/ImageNet/watermarks/watermark_rgba.png    (run convert_watermark_to_rgba once)
# Submit with:  sbatch apptainer/resnet/run_tow_truck_wm_ranks.slurm
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

# mthesis.* imports are absolute from the repo root; direnv is not active inside
# the container, so PYTHONPATH must be set explicitly.
apptainer run --nv \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    "$CONTAINER" \
    python -m mthesis.metrics.tow_truck_wm_ranks
