#!/bin/bash
#SBATCH --job-name=mlp-watermark-experiment
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --output=logs/job-%j.out
#SBATCH --error=logs/job-%j.err
#
# Trains the watermark-comparison MLPs: for both zero_vs_one and loop_vs_noloop,
# one source+target pair on clean MNIST and one source+target pair with the
# CleverHans artifact stamped on positive-class images. Both pairs use
# mthesis.run.mlp.run_train_mlp -- the same stage 1 module
# apptainer/run_pipeline.slurm runs -- just pointed at separate
# ckpts_root dirs so the clean and watermarked checkpoints don't collide.
# Source and target share one architecture per run (SRC_ARCH == TGT_ARCH
# below), so the two MLPs being compared only differ in the watermark.
#
#   Clean checkpoints      -> ckpts/mlp_watermark_experiment/clean/...
#   Watermarked checkpoints -> ckpts/mlp_watermark_experiment/watermark/...
#
# Next: apptainer/mlp/run_confusion_matrix.slurm compares the two on the
# MNIST test split.
#
# Needs MNIST already fetched (see apptainer/mlp/load_MNIST.slurm).
# Submit with:  sbatch apptainer/mlp/run_mlp_watermark_experiment.slurm
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

PARAMS="params/mlp/watermark_experiment.json"
# SRC_ARCH/TGT_ARCH: name of a params/mlp/vision_model/<name>.yaml file. Kept
# equal so the watermark comparison isn't confounded by architecture.
SRC_ARCH="${SRC_ARCH:-mlp_128_64_32}"
TGT_ARCH="${TGT_ARCH:-mlp_128_64_32}"
CLEAN_CKPTS_ROOT="ckpts/mlp_watermark_experiment/clean"
WATERMARK_CKPTS_ROOT="ckpts/mlp_watermark_experiment/watermark"

# Flag which hidden layers this run trains (params/mlp/vision_model/<arch>.yaml).
echo "SRC_ARCH=${SRC_ARCH}: $(grep hidden_dims "params/mlp/vision_model/${SRC_ARCH}.yaml")"
echo "TGT_ARCH=${TGT_ARCH}: $(grep hidden_dims "params/mlp/vision_model/${TGT_ARCH}.yaml")"

run_stage() {
    apptainer run --nv \
        --env PYTHONPATH="$REPO_ROOT" \
        --env PYTHONUNBUFFERED=1 \
        "$CONTAINER" \
        python -m "$@"
}

echo "=== [1/2] train clean source+target MLPs ==="
run_stage mthesis.run.mlp.run_train_mlp \
    "params_path=$PARAMS" experiment=all \
    "src_arch=$SRC_ARCH" "tgt_arch=$TGT_ARCH" \
    "ckpts_root=$CLEAN_CKPTS_ROOT"

echo "=== [2/2] train watermarked source+target MLPs ==="
run_stage mthesis.run.mlp.run_train_mlp \
    "params_path=$PARAMS" experiment=all \
    "src_arch=$SRC_ARCH" "tgt_arch=$TGT_ARCH" \
    add_artifact=true "ckpts_root=$WATERMARK_CKPTS_ROOT"

echo "=== Training done; run apptainer/mlp/run_confusion_matrix.slurm next ==="
