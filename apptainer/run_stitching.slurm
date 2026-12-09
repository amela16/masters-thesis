#!/bin/bash
#SBATCH --job-name=stitching
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --chdir=/home/amela16/mthesis
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Stitching accuracy and agreement with the target only, from the models and
# affine maps already on disk (no activations, probes or other metrics):
#   MLP     MNIST test digits the models were trained on, maps ortho, ls and
#           the extra maps of each run_<i>_config.json
#           -> <run dir>/run_<i>_stitching.csv
#   ResNet  5 ImageNet val images per class, maps ls, ortho and the extra maps
#           of RESNET_PARAMS -> <folder>/stitching.csv
# Both are collected into ckpts/stitching/stitching_{mlp,resnet}.csv.
#
# MLP_ROOTS      space-separated MLP roots (default ckpts/mlp_idx2 ckpts/mlp_idx3),
#                none to skip the MLPs
# MLP_VARIANTS   space-separated run folders to include
#                (default vary_data_fix_models vary_data_fix_models_idx3)
# RESNET_ROOTS   space-separated ResNet pool folders (default ckpts/resnet/cleanneg1),
#                none to skip the ResNets
# RESNET_PARAMS  params JSON naming the ResNet extra maps
#                (default params/resnet/vary_data_fix_models.json)
#
# Submit with:  sbatch apptainer/run_stitching.slurm
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "Running on node: $(hostname)"
mkdir -p logs

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"
IMAGENET_MIRROR="/home/space/datasets/imagenet_torchvision"

# Space-separated paths become a hydra list; "none" is the empty list.
hydra_list() {  # hydra_list <a b ...|none>
    [[ "$1" == none ]] && { echo "[]"; return; }
    local items
    read -r -a items <<< "$1"
    (IFS=,; echo "[${items[*]}]")
}

ARGS=(
    "mlp_roots=$(hydra_list "${MLP_ROOTS:-ckpts/mlp_idx2 ckpts/mlp_idx3}")"
    "mlp_variants=$(hydra_list "${MLP_VARIANTS:-vary_data_fix_models vary_data_fix_models_idx3}")"
    "resnet_roots=$(hydra_list "${RESNET_ROOTS:-ckpts/resnet/cleanneg1}")"
    "resnet_params=${RESNET_PARAMS:-params/resnet/vary_data_fix_models.json}"
)

[[ -f "$CONTAINER" ]] \
    || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
[[ -d "$IMAGENET_MIRROR" ]] \
    || { echo "ERROR: ImageNet mirror missing: $IMAGENET_MIRROR" >&2; exit 1; }
echo "RESOLVED: python -m mthesis.run.run_stitching ${ARGS[*]}"

apptainer run --nv \
    --bind "${IMAGENET_MIRROR}:${IMAGENET_MIRROR}" \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    "$CONTAINER" \
    python -m mthesis.run.run_stitching "${ARGS[@]}"
