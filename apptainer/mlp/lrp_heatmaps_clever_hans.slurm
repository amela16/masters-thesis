#!/bin/bash
#SBATCH --job-name=mlp-lrp-clever-hans
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# LRP heatmaps of the native and transferred concept vectors of the Clever Hans
# MLP pair (stamped test images), for zero_vs_one and loop_vs_noloop:
#   v_S, vmean_S                   source probe / diff-of-means on the source front
#   v_T, vmean_T                   target probe / diff-of-means on the target front
#   v_fwd_ortho, v_fwd_ls          logistic probe through A_ortho / A_ls
#   vmean_fwd_ortho, vmean_fwd_ls  diff-of-means through A_ortho / A_ls
#
#   -> ckpts/mlp/<pair>/<concept>/clever_hans_idx{2,3}/run_<i>/lrp/
#        heatmaps.npz, heatmap_cosine_sims.csv, img<i>_digit<d>.png
#
# Needs the Clever Hans models, probes and maps (apptainer/mlp/clever_hans.slurm).
# For the clean models use apptainer/mlp/lrp_heatmaps.slurm.
#
# LAYERS      space-separated layer indices (default "2 3")
# EXPERIMENT  zero_vs_one | loop_vs_noloop | all (default all)
# FORCE       set to 1 to recompute over cached results
#
# Submit with:  sbatch apptainer/mlp/lrp_heatmaps_clever_hans.slurm
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
mkdir -p logs

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

read -r -a LAYERS <<< "${LAYERS:-2 3}"
EXPERIMENT="${EXPERIMENT:-all}"
FORCE="${FORCE:-}"

OVERWRITE=()
case "${FORCE,,}" in
    "" | 0 | false | no | off) : ;;
    1 | true | yes | on) OVERWRITE=(overwrite=true) ;;
    *) echo "ERROR: FORCE must be 0 or 1 (got '$FORCE')" >&2; exit 1 ;;
esac

for layer in "${LAYERS[@]}"; do
    [[ "$layer" == 2 || "$layer" == 3 ]] \
        || { echo "ERROR: LAYERS must be 2 and/or 3 (got '$layer')" >&2; exit 1; }
done
[[ -d ckpts/mlp ]] || { echo "ERROR: no checkpoints under ckpts/mlp" >&2; exit 1; }
[[ -f "$CONTAINER" ]] || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }

for layer in "${LAYERS[@]}"; do
    echo "=== layer ${layer} ==="
    apptainer run --nv \
        --env PYTHONPATH="$REPO_ROOT" \
        --env PYTHONUNBUFFERED=1 \
        --env MPLBACKEND=Agg \
        "$CONTAINER" \
        python -m mthesis.run.mlp.run_lrp_mlp \
            root=ckpts/mlp \
            params_path="params/mlp/clever_hans_idx${layer}.json" \
            experiment="$EXPERIMENT" add_artifact=true \
            ${OVERWRITE[@]+"${OVERWRITE[@]}"}
done
