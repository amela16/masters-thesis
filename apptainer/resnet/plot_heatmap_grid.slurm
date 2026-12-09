#!/bin/bash
#SBATCH --job-name=resnet-plot-heatmap-grid
#SBATCH --exclude=head023
#SBATCH --partition=cpu-2h
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8000
#SBATCH --chdir=/home/amela16/mthesis
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# One heatmap grid per (ResNet size, image, clean|wm) from the saved IG, SHAP
# and LRP heatmaps.npz of the a1 -> tv pair (test/plot_heatmap_grid_resnet.py):
# rows tgt, src, identity, fwd_ortho, rand; columns image, IG, SHAP, LRP.
# Display only -- no model, no images, no GPU.
#
# Reads:
#   ckpts/resnet/cleanneg1/<model>.a1_in1k_<model>.tv_in1k_<L>_<L>_cleanneg1/
#     {explanations,shap,lrp}_ls-ortho-cond1-cond5-cond10-cond30/<family>/heatmaps.npz
# Writes:
#   ckpts/resnet/cleanneg1/heatmap_grid_layer<L>_<family>/<model>_img<id>_<clean|wm>.<format>
#
# Submit with:
#   sbatch apptainer/resnet/plot_heatmap_grid.slurm
#   CUT_LAYER=3 sbatch apptainer/resnet/plot_heatmap_grid.slurm
#   IMAGES=0,3 FORMAT=pdf sbatch apptainer/resnet/plot_heatmap_grid.slurm
#
# CUT_LAYER  3|4 (default 4)
# FAMILY     v|vmean (default vmean)
# MODELS     comma-separated subset of resnet18,resnet34,resnet50 (default all)
# VARIANTS   comma-separated subset of clean,wm (default both)
# IMAGES     comma-separated image ids (default all)
# FORMAT     png|pdf (default png)
#
# NB: set the comma-separated knobs in the SUBMITTING shell -- --export splits
# its own list on commas.
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "Running on node: $(hostname)"
mkdir -p logs

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

CUT_LAYER="${CUT_LAYER:-4}"
FAMILY="${FAMILY:-vmean}"
MODELS="${MODELS:-}"
VARIANTS="${VARIANTS:-}"
IMAGES="${IMAGES:-}"
FORMAT="${FORMAT:-png}"

ARGS=(--layer "$CUT_LAYER" --family "$FAMILY" --format "$FORMAT")
[[ -n "$MODELS" ]] && ARGS+=(--models ${MODELS//,/ })
[[ -n "$VARIANTS" ]] && ARGS+=(--variants ${VARIANTS//,/ })
[[ -n "$IMAGES" ]] && ARGS+=(--images ${IMAGES//,/ })

[[ -f "$CONTAINER" ]] \
    || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
echo "RESOLVED: python -m test.plot_heatmap_grid_resnet ${ARGS[*]}"

apptainer run \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    --env MPLBACKEND=Agg \
    "$CONTAINER" \
    python -m test.plot_heatmap_grid_resnet "${ARGS[@]}"
