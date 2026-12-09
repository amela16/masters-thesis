#!/bin/bash
#SBATCH --job-name=resnet-activation-size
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
# Typical activation size at the steering cut layers, to put alpha on a
# comparable scale across models (steering adds alpha * unit-vector to every
# spatial position, so raw alpha is an absolute distance in each model's own
# activation space).
#
# For resnet{18,34,50}.{a1,a3,tv}_in1k at layer3 and layer4, records rms_norm
# (the typical size) of the per-position channel vectors.
#
# Writes one table (a row per model x layer), rewritten after every model:
#   ckpts/resnet/activation_size/activation_size.csv
#
# Needs only the pretrained timm weights and the shared ImageNet val set.
#
# Submit with:
#   sbatch apptainer/resnet/activation_size.slurm                 # truck images
#   IMAGE_SET=val IMAGES_PER_CLASS=5 \
#       OUTPUT=ckpts/resnet/activation_size/activation_size_val.csv \
#       sbatch apptainer/resnet/activation_size.slurm             # 5k val images
#
# MODELS            comma-separated timm names (default: the nine above)
# LAYERS            comma-separated cut-layer indices (default 3,4)
# IMAGE_SET         truck | val (default truck = the 250 val images of the five
#                   truck-confusion classes the steering sweeps run on)
# IMAGES_PER_CLASS  cap on images per class (default: all)
# BATCH_SIZE        images per forward batch (default 100)
# OUTPUT            CSV path (default above)
#
# NB: set the comma-separated knobs (MODELS, LAYERS) in the SUBMITTING shell --
# --export splits its own list on commas.
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
echo "Running on node: $(hostname)"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

MODELS="${MODELS:-}"
LAYERS="${LAYERS:-}"
IMAGE_SET="${IMAGE_SET:-}"
IMAGES_PER_CLASS="${IMAGES_PER_CLASS:-}"
BATCH_SIZE="${BATCH_SIZE:-}"
OUTPUT="${OUTPUT:-}"

ARGS=("num_workers=${SLURM_CPUS_PER_TASK:-8}")
[[ -n "$MODELS" ]] && ARGS+=("models=[$MODELS]")
[[ -n "$LAYERS" ]] && ARGS+=("layers=[$LAYERS]")
[[ -n "$IMAGE_SET" ]] && ARGS+=("image_set=$IMAGE_SET")
[[ -n "$IMAGES_PER_CLASS" ]] && ARGS+=("images_per_class=$IMAGES_PER_CLASS")
[[ -n "$BATCH_SIZE" ]] && ARGS+=("batch_size=$BATCH_SIZE")
[[ -n "$OUTPUT" ]] && ARGS+=("output=$OUTPUT")

IMAGENET_MIRROR="/home/space/datasets/imagenet_torchvision"
[[ -f "$CONTAINER" ]] \
    || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
[[ -d "$IMAGENET_MIRROR" ]] \
    || { echo "ERROR: ImageNet mirror missing: $IMAGENET_MIRROR" >&2; exit 1; }
echo "RESOLVED: python -m mthesis.run.resnet.run_activation_size ${ARGS[*]}"

# mthesis.* imports are absolute from the repo root; direnv is not active inside
# the container, so PYTHONPATH must be set explicitly. The shared ImageNet val
# set lives outside $HOME, so it needs an explicit bind mount too.
apptainer run --nv \
    --bind "${IMAGENET_MIRROR}:${IMAGENET_MIRROR}" \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    "$CONTAINER" \
    python -m mthesis.run.resnet.run_activation_size "${ARGS[@]}"
