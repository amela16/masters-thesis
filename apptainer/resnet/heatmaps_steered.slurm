#!/bin/bash
#SBATCH --job-name=resnet-heatmaps-steered
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000
#SBATCH --chdir=/home/amela16/mthesis
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Heatmaps of the target model's tow-truck and garbage-truck logits, unsteered vs steered at the
# cut layer along vmean_T, vmean_fwd_ortho, vmean_fwd_ls and the random control v_T_random, on
# clean (steered +alpha, adding the watermark) and watermarked (steered -alpha, removing it)
# ImageNet val images of tow truck, fire engine, pickup and moving van; cleanneg1 ckpts.
#
# Writes to ckpts/resnet/cleanneg1/<pair>_<L>_<L>_cleanneg1/steered_heatmaps_<method>/<explain_class>/:
#   heatmaps.npz, <direction>/<image_class>_<image>.png
#
# Submit with:
#   sbatch apptainer/resnet/heatmaps_steered.slurm
#   METHODS=lrp,ig,shap sbatch apptainer/resnet/heatmaps_steered.slurm
#   VISION_MODELS=resnet18,resnet18_robustness,resnet34,resnet50 sbatch apptainer/resnet/heatmaps_steered.slurm
#   ALPHAS=0.5,1,2 CUT_LAYER=4 MAX_IMAGES=5 sbatch apptainer/resnet/heatmaps_steered.slurm
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "Running on node: $(hostname)"
mkdir -p logs

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"
IMAGENET_MIRROR="/home/space/datasets/imagenet_torchvision"

VISION_MODELS="${VISION_MODELS:-resnet18}"
METHODS="${METHODS:-lrp}"
CUT_LAYER="${CUT_LAYER:-3}"
ALPHAS="${ALPHAS:-0.25,0.5,0.75,1}"
MAX_IMAGES="${MAX_IMAGES:-10}"

[[ -f "$CONTAINER" ]] || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
[[ -d "$IMAGENET_MIRROR" ]] || { echo "ERROR: ImageNet mirror missing: $IMAGENET_MIRROR" >&2; exit 1; }

for variant in ${VISION_MODELS//,/ }; do
    [[ -f "params/resnet/vision_model/${variant}.yaml" ]] \
        || { echo "ERROR: no such model variant: $variant" >&2; exit 1; }
    for method in ${METHODS//,/ }; do
        ARGS=("vision_model=$variant" "cut_layer=$CUT_LAYER" "clean_neg_frac=1.0"
              "method=$method" "alphas=[$ALPHAS]" "max_images=$MAX_IMAGES" "overwrite=true")
        echo "RESOLVED: python -m mthesis.run.resnet.run_steered_heatmaps_resnet ${ARGS[*]}"
        apptainer run --nv \
            --bind "${IMAGENET_MIRROR}:${IMAGENET_MIRROR}" \
            --env PYTHONPATH="$REPO_ROOT" \
            --env PYTHONUNBUFFERED=1 \
            --env MPLBACKEND=Agg \
            "$CONTAINER" \
            python -m mthesis.run.resnet.run_steered_heatmaps_resnet "${ARGS[@]}"
    done
done
