#!/bin/bash
#SBATCH --job-name=resnet-model-sensitivity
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
# Two sensitivity figures per vision-model pair, on the ImageNet val images of
# garbage truck, tow truck, fire engine, pickup and moving van:
#   watermark  delta p_j = p_j^wm(s) - p_j^clean of the target model against the
#              watermark scale s, p_j the fraction of all images predicted as j
#              (argmax over the five truck classes)
#   steering   own-class rank among the five truck classes of the target model
#              when the layer-<L> tokens are steered along vmean_T,
#              vmean_fwd_ortho, vmean_fwd_ls and vmean_fwd_random: s < 0 on
#              watermarked, s >= 0 on clean images; mean rank and fraction ranked first
#
# Writes to ckpts/resnet/cleanneg1/<src>_<tgt>_<L>_<L>_cleanneg1/:
#   delta_prediction_frequency_scale_sweep.{csv,png}
#   model_steering_sensitivity.{csv,png}, model_steering_sensitivity_top1.png
#                                                   (TOKENS=covered)
#   model_steering_sensitivity_alltokens.{csv,png},
#   model_steering_sensitivity_alltokens_top1.png   (TOKENS=all)
#
# Submit with:
#   sbatch apptainer/resnet/model_sensitivity.slurm
#   VISION_MODELS=resnet18,resnet18_robustness,resnet34,resnet34_robustness,resnet50,resnet50_robustness \
#       sbatch apptainer/resnet/model_sensitivity.slurm
#   STAGES=steering TOKENS=all sbatch apptainer/resnet/model_sensitivity.slurm
#
# VISION_MODELS  params/resnet/vision_model/<name>.yaml names (default resnet18 = a1 -> tv;
#                *_robustness = tv -> a1)
# STAGES         watermark,steering (default both)
# CUT_LAYER      layer the probes/maps were fitted at (default 3)
# TOKENS         covered | all -- steered tokens (default covered)
# SCALES         watermark scales (default 0.1,...,1.2)
# STRENGTHS      steering strengths (default -1,-0.75,...,1)
# MAX_IMAGES     val images per class (default 50, all of them)
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "Running on node: $(hostname)"
mkdir -p logs

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"
IMAGENET_MIRROR="/home/space/datasets/imagenet_torchvision"

VISION_MODELS="${VISION_MODELS:-resnet18}"
STAGES="${STAGES:-watermark,steering}"
CUT_LAYER="${CUT_LAYER:-3}"
TOKENS="${TOKENS:-covered}"

[[ -f "$CONTAINER" ]] || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
[[ -d "$IMAGENET_MIRROR" ]] || { echo "ERROR: ImageNet mirror missing: $IMAGENET_MIRROR" >&2; exit 1; }
for variant in ${VISION_MODELS//,/ }; do
    [[ -f "params/resnet/vision_model/${variant}.yaml" ]] \
        || { echo "ERROR: no such model variant: $variant" >&2; exit 1; }
done

for variant in ${VISION_MODELS//,/ }; do
    for stage in ${STAGES//,/ }; do
        ARGS=("vision_model=$variant" "cut_layer=$CUT_LAYER" "clean_neg_frac=1.0" "overwrite=true")
        [[ -n "${MAX_IMAGES:-}" ]] && ARGS+=("max_images=$MAX_IMAGES")
        case "$stage" in
            watermark)
                MODULE=mthesis.run.resnet.run_watermark_sensitivity_resnet
                [[ -n "${SCALES:-}" ]] && ARGS+=("scales=[$SCALES]")
                ;;
            steering)
                MODULE=mthesis.run.resnet.run_steering_sensitivity_resnet
                ARGS+=("tokens=$TOKENS")
                [[ -n "${STRENGTHS:-}" ]] && ARGS+=("strengths=[$STRENGTHS]")
                ;;
            *) echo "ERROR: unknown stage '$stage' (watermark|steering)" >&2; exit 1 ;;
        esac
        echo "RESOLVED: python -m $MODULE ${ARGS[*]}"
        apptainer run --nv \
            --bind "${IMAGENET_MIRROR}:${IMAGENET_MIRROR}" \
            --env PYTHONPATH="$REPO_ROOT" \
            --env PYTHONUNBUFFERED=1 \
            --env MPLBACKEND=Agg \
            "$CONTAINER" \
            python -m "$MODULE" "${ARGS[@]}"
    done
done
