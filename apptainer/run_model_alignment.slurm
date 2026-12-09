#!/bin/bash
#SBATCH --job-name=model-alignment
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000
#SBATCH --chdir=/home/amela16/mthesis
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --signal=B:USR1@600
#
# Model-alignment evaluation of A_ortho, A_ls, A_cond1/5/10/30, A_random and
# A_identity for the runs in ckpts/mlp_idx2, ckpts/mlp_idx3 and
# ckpts/resnet/cleanneg1: reconstruction error, cosine similarity, stitched-model
# accuracy and stitched-model prediction agreement.
#
# Writes 12 CSV files (one per metric and dataset) to ckpts/evaluation/.
# ResNet activations live on node-local /temp, so missing ones are re-extracted.
#
# Finished runs are kept in ckpts/evaluation/parts until all CSV files are
# written. Ten minutes before the time limit the job submits itself again and
# the new job resumes from there.
#
# Submit with:  sbatch apptainer/run_model_alignment.slurm
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "Running on node: $(hostname)"
mkdir -p logs ckpts/evaluation

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"
IMAGENET_MIRROR="/home/space/datasets/imagenet_torchvision"

[[ -f "$CONTAINER" ]] \
    || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
[[ -d "$IMAGENET_MIRROR" ]] \
    || { echo "ERROR: ImageNet mirror missing: $IMAGENET_MIRROR" >&2; exit 1; }
[[ -w /temp ]] \
    || { echo "ERROR: /temp scratch missing or not writable on $(hostname)" >&2; exit 1; }

resubmit() {
    echo "Time limit near: resubmitting"
    kill "$pid" 2>/dev/null || true
    wait "$pid" || true
    sbatch apptainer/run_model_alignment.slurm
    exit 0
}
trap resubmit USR1

# In the background, since bash runs the trap only once the foreground command returns.
apptainer run --nv \
    --bind /temp \
    --bind "${IMAGENET_MIRROR}:${IMAGENET_MIRROR}" \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    "$CONTAINER" \
    python -m mthesis.run.run_model_alignment &
pid=$!
wait "$pid"
