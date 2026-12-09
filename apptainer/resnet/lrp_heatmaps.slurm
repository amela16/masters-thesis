#!/bin/bash
#SBATCH --job-name=resnet-lrp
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
# EpsilonGammaBox LRP heatmaps of the stitched concept heads (families v, vmean; heads
# src, tgt, identity, rand, fwd_/geo_ of ls, ortho, cond1/5/10/30) on the same
# clean + watermarked test images as run_explainmethods_resnet, cut layer CUT_LAYER (default 4),
# cleanneg1, a1 -> tv pair of each size.
#
# Writes to ckpts/resnet/cleanneg1/<pair>_<L>_<L>_cleanneg1/lrp_ls-ortho-cond1-cond5-cond10-cond30/<family>/:
#   heatmaps.npz, img<id>_<clean|wm>.png
#
# Submit with:
#   sbatch apptainer/resnet/lrp_heatmaps.slurm
#   VISION_MODELS=resnet50 sbatch apptainer/resnet/lrp_heatmaps.slurm
#   CUT_LAYER=3 sbatch apptainer/resnet/lrp_heatmaps.slurm
#   CUT_LAYER=3 MAPS=random sbatch apptainer/resnet/lrp_heatmaps.slurm
#
# MAPS  comma-separated maps to explain (default ls,ortho,cond1,cond5,cond10,cond30),
#       written to lrp_<maps>/, so a subset never overwrites the default folder
# PREPROCESSING  native (default) | tv -- tv_in1k's transform for source and target,
#       reads and writes ckpts/resnet_tvprep/ instead of ckpts/resnet/
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "Running on node: $(hostname)"
mkdir -p logs

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"
IMAGENET_MIRROR="/home/space/datasets/imagenet_torchvision"

VISION_MODELS="${VISION_MODELS:-resnet18,resnet34,resnet50}"
CUT_LAYER="${CUT_LAYER:-4}"
PREPROCESSING="${PREPROCESSING:-native}"

[[ -f "$CONTAINER" ]] || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
[[ -d "$IMAGENET_MIRROR" ]] || { echo "ERROR: ImageNet mirror missing: $IMAGENET_MIRROR" >&2; exit 1; }
[[ "$PREPROCESSING" == native || "$PREPROCESSING" == tv ]] \
    || { echo "ERROR: PREPROCESSING must be native or tv (got '$PREPROCESSING')" >&2; exit 1; }

for variant in ${VISION_MODELS//,/ }; do
    [[ -f "params/resnet/vision_model/${variant}.yaml" ]] \
        || { echo "ERROR: no such model variant: $variant" >&2; exit 1; }
    ARGS=("vision_model=$variant" "cut_layer=$CUT_LAYER" "clean_neg_frac=1.0" "overwrite=true")
    [[ -n "${MAPS:-}" ]] && ARGS+=("maps=[$MAPS]")
    echo "RESOLVED: RESNET_PREPROCESSING=$PREPROCESSING python -m mthesis.run.resnet.run_lrp_resnet ${ARGS[*]}"
    apptainer run --nv \
        --bind "${IMAGENET_MIRROR}:${IMAGENET_MIRROR}" \
        --env PYTHONPATH="$REPO_ROOT" \
        --env PYTHONUNBUFFERED=1 \
        --env RESNET_PREPROCESSING="$PREPROCESSING" \
        --env MPLBACKEND=Agg \
        "$CONTAINER" \
        python -m mthesis.run.resnet.run_lrp_resnet "${ARGS[@]}"
done
