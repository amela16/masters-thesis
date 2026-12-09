#!/bin/bash
#SBATCH --job-name=test-temp-io
#SBATCH --exclude=head023
#SBATCH --partition=cpu-test
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2000
#SBATCH --time=00:15:00
#SBATCH --output=logs/job-%j.out
#SBATCH --error=logs/job-%j.err
#
# Sanity check that the cluster's /temp scratch dir is writable and
# re-readable from inside the container (same bind used by
# run_a_variants.slurm). Submit with:
#   sbatch apptainer/test/run_test_temp_io.slurm
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

# --bind /temp: the scratch dir is outside $HOME, so the container must mount it.
apptainer run \
    --bind /temp \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    "$CONTAINER" \
    python test/test_temp_io.py
