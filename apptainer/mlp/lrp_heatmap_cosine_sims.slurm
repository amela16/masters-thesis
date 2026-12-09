#!/bin/bash
#SBATCH --job-name=mlp-lrp-cosine-sims
#SBATCH --exclude=head023
#SBATCH --partition=cpu-2h
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# LRP heatmaps of every pos and neg MNIST test image and their pairwise cosine
# and Spearman similarities, for zero_vs_one and loop_vs_noloop, every run of
# the layer 2 and layer 3 configs (mthesis.run.mlp.run_lrp_mlp n_per_class=null).
# Heads, each a model front up to the cut layer with a concept vector on top:
#   v_S, vmean_S                    source probe / diff-of-means, source front
#   v_T, vmean_T                    target probe / diff-of-means, target front
#   v_fwd_ortho, v_fwd_ls           source probe through A_ortho / A_ls, target front
#   vmean_fwd_ortho, vmean_fwd_ls   source diff-of-means through A_ortho / A_ls
# Every one of the 28 head pairs is scored per image.
#
#   -> ckpts/mlp_idx{2,3}/<pair>/<concept>/<folder>/run_<i>/lrp_testset/
#        heatmaps.npz             images, labels, heatmap_/logit_/threshold_<head>
#        heatmap_cosine_sims.csv  run, img_idx, digit, positive, pair, cosine_sim, spearman
#   -> ckpts/mlp_idx{2,3}/<pair>/<concept>/<folder>/lrp_testset/
#        heatmap_cosine_sims_summary.csv  mean/std over images and runs per pair
#
# Needs stages 1-3 for each run (models, probes, affine maps). The 10-per-digit
# heatmaps and pngs under run_<i>/lrp/ (apptainer/mlp/lrp_heatmaps.slurm) are
# left untouched. Batched LRP on an MLP is fast, so no GPU.
#
# LAYERS      space-separated layer indices (default "2 3")
#             2: ckpts/mlp_idx2 with params/mlp/vary_data_fix_models.json
#             3: ckpts/mlp_idx3 with params/mlp/vary_data_fix_models_idx3.json
# EXPERIMENT  zero_vs_one | loop_vs_noloop | all (default all)
# PAIR        architecture pair folder (default mlp_128_64_32_mlp_128_64_32)
# FORCE       set to 1 to recompute over cached results
#
# Submit with:  sbatch apptainer/mlp/lrp_heatmap_cosine_sims.slurm
#               LAYERS=3 EXPERIMENT=loop_vs_noloop sbatch apptainer/mlp/lrp_heatmap_cosine_sims.slurm
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
mkdir -p logs

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

read -r -a LAYERS <<< "${LAYERS:-2 3}"
EXPERIMENT="${EXPERIMENT:-all}"
PAIR="${PAIR:-mlp_128_64_32_mlp_128_64_32}"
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
    [[ -d "ckpts/mlp_idx${layer}/${PAIR}" ]] \
        || { echo "ERROR: no checkpoints under ckpts/mlp_idx${layer}/${PAIR}" >&2; exit 1; }
done
[[ -f "$CONTAINER" ]] || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }

for layer in "${LAYERS[@]}"; do
    echo "=== layer ${layer} ==="
    apptainer run \
        --env PYTHONPATH="$REPO_ROOT" \
        --env PYTHONUNBUFFERED=1 \
        --env MPLBACKEND=Agg \
        "$CONTAINER" \
        python -m mthesis.run.mlp.run_lrp_mlp \
            root="ckpts/mlp_idx${layer}" \
            pair="$PAIR" \
            params_path="${PARAMS_BY_LAYER[$layer]}" \
            experiment="$EXPERIMENT" \
            n_per_class=null \
            ${OVERWRITE[@]+"${OVERWRITE[@]}"}
done
