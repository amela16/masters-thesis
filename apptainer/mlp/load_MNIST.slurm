#!/bin/bash
#SBATCH --job-name=mlp-load-mnist
#SBATCH --exclude=head023
#SBATCH --partition=cpu-2h
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8000
#SBATCH --output=logs/job-%j.out
#SBATCH --error=logs/job-%j.err
#
# Download the MNIST train/test splits into <repo>/data/images (torchvision
# cache layout). Run this once before the MLP experiments so the compute nodes
# don't each try to fetch it.
#
# Submit with:  sbatch apptainer/mlp/load_MNIST.slurm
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
apptainer run \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    "$CONTAINER" \
    python - <<'PY'
from torchvision import datasets

from mthesis.utils.paths import get_git_root

root = get_git_root() / "data" / "images"
datasets.MNIST(root=root, train=True, download=True)
datasets.MNIST(root=root, train=False, download=True)
print("MNIST ready at", root)
PY
