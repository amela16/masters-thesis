#!/bin/bash
#SBATCH --job-name=mlp-classifier-agreement
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Per-image agreement between native and transferred concept classifiers
# (v_T/vmean_T and v_S/vmean_S vs their fwd/geo transfers under every map) for
# every MLP run under ROOTS, on the pos|neg digits of each concept. Writes
# agreement_<SPLIT>.csv and agreement_<SPLIT>_summary.csv to OUT.
#
# Needs: mthesis.run.mlp.run_train_cavs_affinemaps_mlp already run for each model
# dir (run_<i>_{source,target}_idx<L>.h5, *.joblib, *_vmean.npz, run_<i>_A_*.npz).
#
# ROOTS     space-separated checkpoint roots (default ckpts/mlp)
# VARIANTS  space-separated run folders to include
#           (default vary_data_fix_models vary_data_fix_models_idx3)
# SPLIT     train | val | test (default test)
# OUT       output directory (default ckpts/mlp_classifier_agreement)
#
# Submit with:  sbatch apptainer/mlp/run_classifier_agreement.slurm
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

read -r -a ROOTS <<< "${ROOTS:-ckpts/mlp}"
read -r -a VARIANTS <<< "${VARIANTS:-vary_data_fix_models vary_data_fix_models_idx3}"
SPLIT="${SPLIT:-test}"
OUT="${OUT:-ckpts/mlp_classifier_agreement}"

apptainer run --nv \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    "$CONTAINER" \
    python -m test.table_classifier_agreement_mlp \
        "${ROOTS[@]}" \
        --variants "${VARIANTS[@]}" \
        --split "$SPLIT" \
        --out "$OUT"
