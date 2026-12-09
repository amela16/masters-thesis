#!/bin/bash
#SBATCH --job-name=mlp-lrp
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# LRP heatmaps of the native and transferred concept vectors of the MLP pair,
# 10 test images per digit, for zero_vs_one and loop_vs_noloop, every run of
# the layer 2 and layer 3 configs:
#   v_S, vmean_S                   source probe / diff-of-means on the source front
#   v_T, vmean_T                   target probe / diff-of-means on the target front
#   v_fwd_ortho, v_fwd_ls          logistic probe through A_ortho / A_ls
#   vmean_fwd_ortho, vmean_fwd_ls  diff-of-means through A_ortho / A_ls
#
#   -> ckpts/mlp_idx{2,3}/<pair>/<concept>/<folder>/run_<i>/lrp/
#        heatmaps.npz, heatmap_cosine_sims.csv, img<i>_digit<d>.png
#   -> ckpts/mlp_idx{2,3}/<pair>/<concept>/<folder>/lrp/heatmap_cosine_sims_summary.csv
#
# Needs stages 1-3 for each run (models, probes, affine maps). For the Clever Hans
# models use apptainer/mlp/lrp_heatmaps_clever_hans.slurm, for the whole test set
# apptainer/mlp/lrp_heatmap_cosine_sims.slurm.
#
# LAYERS      space-separated layer indices (default "2 3")
#             2: ckpts/mlp_idx2 with params/mlp/vary_data_fix_models.json
#             3: ckpts/mlp_idx3 with params/mlp/vary_data_fix_models_idx3.json
# EXPERIMENT  zero_vs_one | loop_vs_noloop | all (default all)
# FORCE       set to 1 to recompute over cached results
#
# Submit with:  sbatch apptainer/mlp/lrp_heatmaps.slurm
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
mkdir -p logs

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

read -r -a LAYERS <<< "${LAYERS:-2 3}"
EXPERIMENT="${EXPERIMENT:-all}"
FORCE="${FORCE:-}"
declare -A PARAMS_BY_LAYER=(
    [2]=params/mlp/vary_data_fix_models.json
    [3]=params/mlp/vary_data_fix_models_idx3.json
)

OVERWRITE=()
case "${FORCE,,}" in
    "" | 0 | false | no | off) : ;;
    1 | true | yes | on) OVERWRITE=(overwrite=true) ;;
    *) echo "ERROR: FORCE must be 0 or 1 (got '$FORCE')" >&2; exit 1 ;;
esac

for layer in "${LAYERS[@]}"; do
    [[ -n "${PARAMS_BY_LAYER[$layer]:-}" ]] \
        || { echo "ERROR: LAYERS must be 2 and/or 3 (got '$layer')" >&2; exit 1; }
    [[ -d "ckpts/mlp_idx${layer}" ]] \
        || { echo "ERROR: no checkpoints under ckpts/mlp_idx${layer}" >&2; exit 1; }
done
[[ -f "$CONTAINER" ]] || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }

for layer in "${LAYERS[@]}"; do
    echo "=== layer ${layer} ==="
    apptainer run --nv \
        --env PYTHONPATH="$REPO_ROOT" \
        --env PYTHONUNBUFFERED=1 \
        --env MPLBACKEND=Agg \
        "$CONTAINER" \
        python -m mthesis.run.mlp.run_lrp_mlp \
            root="ckpts/mlp_idx${layer}" \
            params_path="${PARAMS_BY_LAYER[$layer]}" \
            experiment="$EXPERIMENT" \
            ${OVERWRITE[@]+"${OVERWRITE[@]}"}
done
