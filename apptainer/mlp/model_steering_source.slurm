#!/bin/bash
#SBATCH --job-name=mlp-model-steering-source
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Source-model steering for the MLPs: the own-model reference for the
# target-model sweep of run_metrics_mlp. Steers the SOURCE model at the source
# layer along v_S, vmean_S and a norm-matched random v_S_random (no affine
# map), on the model digits, for every architecture pair, concept and run of
# the layer 2 and layer 3 configs. Writes per run, next to the target sweep:
#   <root>/<pair>/<concept>/<folder>/run_<i>/run_<i>_<concept>_model_steering_source.npz
#
# Needs: stages 1-3 already run for each run dir (run_<i>_source.pth,
# run_<i>_source_<concept>.joblib, run_<i>_source_vmean.npz).
#
# LAYERS      space-separated layer indices to run (default "2 3")
#             2: ckpts/mlp_idx2 with params/mlp/vary_data_fix_models.json
#             3: ckpts/mlp_idx3 with params/mlp/vary_data_fix_models_idx3.json
# EXPERIMENT  zero_vs_one | loop_vs_noloop | all (default all)
#
# Submit with:  sbatch apptainer/mlp/model_steering_source.slurm
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

read -r -a LAYERS <<< "${LAYERS:-2 3}"
EXPERIMENT="${EXPERIMENT:-all}"
declare -A PARAMS_BY_LAYER=(
    [2]=params/mlp/vary_data_fix_models.json
    [3]=params/mlp/vary_data_fix_models_idx3.json
)

# Preflight: fail before the container starts, not halfway through the loop.
for layer in "${LAYERS[@]}"; do
    [[ -n "${PARAMS_BY_LAYER[$layer]:-}" ]] \
        || { echo "ERROR: LAYERS must be 2 and/or 3 (got '$layer')" >&2; exit 1; }
    [[ -d "ckpts/mlp_idx${layer}" ]] \
        || { echo "ERROR: no checkpoints under ckpts/mlp_idx${layer}" >&2; exit 1; }
done
[[ -f "$CONTAINER" ]] \
    || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }

for layer in "${LAYERS[@]}"; do
    echo "=== layer ${layer} ==="
    apptainer run --nv \
        --env PYTHONPATH="$REPO_ROOT" \
        --env PYTHONUNBUFFERED=1 \
        "$CONTAINER" \
        python -m mthesis.run.mlp.run_source_model_steering_mlp \
            root="ckpts/mlp_idx${layer}" \
            params_path="${PARAMS_BY_LAYER[$layer]}" \
            experiment="$EXPERIMENT"
done
