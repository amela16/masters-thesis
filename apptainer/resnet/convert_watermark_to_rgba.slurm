#!/bin/bash
#SBATCH --job-name=convert-watermark
#SBATCH --exclude=head023
#SBATCH --partition=cpu-2h
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4000
#SBATCH --output=logs/job-%j.out
#SBATCH --error=logs/job-%j.err
#
# One-off: key the raw watermark photo into the RGBA PNG the ResNet experiment
# stamps onto clean garbage-truck images. Reads data/images/ImageNet/watermarks/watermark.jpg
# and writes data/images/ImageNet/watermarks/watermark_rgba.png (keeps only yellow->green logo
# pixels, everything else transparent).
#
# Run once before the ResNet experiment (run_watermark_garbage_truck.slurm).
# No GPU, no HF_TOKEN: pure PIL/numpy on CPU.
#
# Needs:
#   data/images/ImageNet/watermarks/watermark.jpg   (the raw watermark photo)
# Submit with:  sbatch apptainer/resnet/convert_watermark_to_rgba.slurm
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

apptainer run \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    "$CONTAINER" \
    python -m mthesis.preprocess.convert_watermark_to_rgba
