#!/bin/bash
#SBATCH --job-name=resnet-confusion-matrix-scale-sweep
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --output=logs/job-%j.out
#SBATCH --error=logs/job-%j.err
#
# Sweeps the watermark scale (WATERMARK_SCALES in test/confusion_resnet_matrix.py)
# for the pretrained ResNet source/target watermark confusion-matrix eval
# (mthesis/run/resnet/run_evaluate_watermark_class_confusion.py), one run per
# (vision model, scale) pair. All outputs land in one test folder per vision
# model, with the scale encoded in every filename, under
# ckpts/resnet/test/watermark_scale_sweep/<vision-model>/.
#
# Pass the vision models as arguments to the script -- NOT as an environment
# variable, which only reaches the job if the cluster propagates the submitting
# environment (--export), and silently falls back to every config if it does
# not, making concurrent jobs race on the same output folders:
#   sbatch apptainer/resnet/test_confusion_matrix_scale.slurm resnet18_robustness2
# With no arguments it sweeps DEFAULT_VISION_MODELS in
# test/confusion_resnet_matrix.py (the a3 -> tv and tv -> a3 pairs); only ever
# submit that form as a single job.
#
# Needs:
#   /home/space/datasets/imagenet_torchvision/data/val   (shared ImageNet val set)
#   data/images/ImageNet/watermarks/watermark_rgba.png   (run convert_watermark_to_rgba.slurm once)
# Submit with:
#   sbatch apptainer/resnet/test_confusion_matrix_scale.slurm
#
# One config per job on the short test partition (4 scales each, ~1/6 of the
# work, so each fits well inside the gpu-test limit) -- the command-line flags
# override the #SBATCH directives above, and the config name goes last, after
# the script:
#   sbatch --partition=gpu-test -J wm-scale-r18-a3-tv \
#       apptainer/resnet/test_confusion_matrix_scale.slurm resnet18_robustness2
#
# PREPROCESSING  native (default) | tv -- tv_in1k's transform for source and target,
#       writes to ckpts/resnet_tvprep/ instead of ckpts/resnet/. Pass it via
#       --export so it reaches the job:
#   sbatch --export=ALL,PREPROCESSING=tv \
#       apptainer/resnet/test_confusion_matrix_scale.slurm resnet18
set -euo pipefail

PREPROCESSING="${PREPROCESSING:-native}"
[[ "$PREPROCESSING" == native || "$PREPROCESSING" == tv ]] \
    || { echo "ERROR: PREPROCESSING must be native or tv (got '$PREPROCESSING')" >&2; exit 1; }

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
echo "VISION_MODELS=$*"
echo "PREPROCESSING=$PREPROCESSING"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

# mthesis.* imports are absolute from the repo root; direnv is not active inside
# the container, so PYTHONPATH must be set explicitly. The shared ImageNet
# val set lives outside $HOME, so it needs an explicit bind mount too.
apptainer run --nv \
    --bind /home/space/datasets/imagenet_torchvision:/home/space/datasets/imagenet_torchvision \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    --env RESNET_PREPROCESSING="$PREPROCESSING" \
    --env MPLBACKEND=Agg \
    "$CONTAINER" \
    python test/confusion_resnet_matrix.py "$@"
