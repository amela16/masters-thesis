#!/bin/bash
#SBATCH --job-name=mlp-pearson-correlation
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --output=logs/job-%j.out
#SBATCH --error=logs/job-%j.err
#
# Raw vs. transferred per-dimension Pearson correlation for every fitted
# affine map of every run in the MODEL_DIRS below (both experiments), scored
# on the held-out test split of the stored activation .h5 files. Upserts one
# row per (A_type, experiment, source_model, target_model, split, run) into
# ckpts/mlp/pearson_correlations.csv.
#
# Needs: mthesis.run.mlp.run_train_cavs_affinemaps_mlp already run for each model
# dir (run_<i>_{source,target}_idx<L>.h5 + run_<i>_A_*.npz on disk).
# Submit with:  sbatch apptainer/mlp/run_pearson_correlation.slurm
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

MODEL_DIRS=(
    mlp_128_64_32_mlp_128_64_32
    mlp_256_128_64_robustness_mlp_256_128_64_robustness
    mlp_64_32_16_robustness_mlp_64_32_16_robustness
)

apptainer run --nv \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    --env MPLBACKEND=Agg \
    "$CONTAINER" \
    python -m mthesis.run.mlp.calculate_pearson_correlation \
        "model_dirs=[$(IFS=,; echo "${MODEL_DIRS[*]}")]" \
        mlp_root=ckpts/mlp \
        out_csv=ckpts/mlp/pearson_correlations.csv
