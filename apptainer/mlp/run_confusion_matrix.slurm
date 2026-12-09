#!/bin/bash
#SBATCH --job-name=mlp-confusion-matrix
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --output=logs/job-%j.out
#SBATCH --error=logs/job-%j.err
#
# Compares the clean vs watermark-trained MLPs (see
# apptainer/mlp/run_mlp_watermark_experiment.slurm) on the MNIST test split,
# for both zero_vs_one and loop_vs_noloop. Writes confusion matrices (.csv), a
# combined figure (.png/.pdf), and watermark-effect metrics (.csv) under
# ckpts/mlp_watermark_experiment/confusion_matrices/<experiment>/.
#
# Needs: apptainer/mlp/run_mlp_watermark_experiment.slurm already run (clean +
# watermarked checkpoints on disk).
# Submit with:  sbatch apptainer/mlp/run_confusion_matrix.slurm
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

apptainer run --nv \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    --env MPLBACKEND=Agg \
    "$CONTAINER" \
    python -m mthesis.run.mlp.run_evaluate_watermark_class_confusion
