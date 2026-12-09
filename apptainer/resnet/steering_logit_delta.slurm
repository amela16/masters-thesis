#!/bin/bash
#SBATCH --job-name=resnet-logit-delta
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
# Garbage-truck logit before vs after steering the TARGET model at layer 3:
#   logits_before = model(x);  logits_after = part2(layer3(x) + alpha * v)
#   delta_logit   = logits_after[:, 569] - logits_before[:, 569]
# for every a1 <-> tv pair of ResNet-18/34/50, truck-confusion val image,
# concept direction and alpha in -8..8.
#
# Writes to ckpts/resnet/steering_logit_delta/:
#   steering_logit_delta_layer<cut><pool>_<model>.csv            per image
#   steering_logit_delta_layer<cut><pool>_<model>_summary.csv    mean per alpha
#   steering_logit_delta_layer<cut><pool>{,_summary}.csv         all pairs of this job
#
# Submit with:
#   sbatch apptainer/resnet/steering_logit_delta.slurm
#   DIRECTIONS=vmean_T,v_T,vmean_fwd_ortho,v_fwd_ortho,v_T_random \
#       sbatch apptainer/resnet/steering_logit_delta.slurm
#
# Knobs (same meaning as in negative_steering.slurm): VISION_MODELS, CUT_LAYER,
# STEER_MAPS, DIRECTIONS, STEER_CLASSES, MAX_IMAGES, ALPHA_MAX, ALPHA_STEP,
# BATCH_SIZE, PROBE_POOL, CLEAN_NEG_FRAC, NORMALIZE_A, PARAMS.
# Set the comma-separated knobs in the SUBMITTING shell, not via --export.
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "Running on node: $(hostname)"
mkdir -p logs

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"
IMAGENET_MIRROR="/home/space/datasets/imagenet_torchvision"

VISION_MODELS="${VISION_MODELS:-resnet18,resnet18_robustness,resnet34,resnet34_robustness,resnet50,resnet50_robustness}"

bool_flag() {  # bool_flag <VAR NAME> <value> <key>
    case "${2,,}" in
        "" | 0 | false | no | off) : ;;
        1 | true | yes | on) ARGS+=("$3=true") ;;
        *) echo "ERROR: $1 must be 0 or 1 (got '$2')" >&2; exit 1 ;;
    esac
}

ARGS=("vision_model=[$VISION_MODELS]")
[[ -n "${CUT_LAYER:-}" ]] && ARGS+=("cut_layer=$CUT_LAYER")
[[ -n "${STEER_MAPS:-}" ]] && ARGS+=("steer_maps=[$STEER_MAPS]")
[[ -n "${DIRECTIONS:-}" ]] && ARGS+=("directions=[$DIRECTIONS]")
[[ -n "${STEER_CLASSES:-}" ]] && ARGS+=("steer_classes=[$STEER_CLASSES]")
[[ -n "${MAX_IMAGES:-}" ]] && ARGS+=("max_images=$MAX_IMAGES")
[[ -n "${ALPHA_MAX:-}" ]] && ARGS+=("alpha_max=$ALPHA_MAX")
[[ -n "${ALPHA_STEP:-}" ]] && ARGS+=("alpha_step=$ALPHA_STEP")
[[ -n "${BATCH_SIZE:-}" ]] && ARGS+=("batch_size=$BATCH_SIZE")
[[ -n "${PROBE_POOL:-}" ]] && ARGS+=("probe_pool=$PROBE_POOL")
[[ -n "${CLEAN_NEG_FRAC:-}" ]] && ARGS+=("clean_neg_frac=$CLEAN_NEG_FRAC")
[[ -n "${PARAMS:-}" ]] && ARGS+=("params=$PARAMS")
bool_flag NORMALIZE_A "${NORMALIZE_A:-}" normalize_a

for variant in ${VISION_MODELS//,/ }; do
    [[ -f "params/resnet/vision_model/${variant}.yaml" ]] \
        || { echo "ERROR: no such model variant: $variant" >&2; exit 1; }
done
[[ -f "$CONTAINER" ]] || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
[[ -d "$IMAGENET_MIRROR" ]] || { echo "ERROR: ImageNet mirror missing: $IMAGENET_MIRROR" >&2; exit 1; }
echo "RESOLVED: python -m mthesis.run.resnet.run_steering_logit_delta ${ARGS[*]}"

apptainer run --nv \
    --bind "${IMAGENET_MIRROR}:${IMAGENET_MIRROR}" \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    "$CONTAINER" \
    python -m mthesis.run.resnet.run_steering_logit_delta "${ARGS[@]}"
