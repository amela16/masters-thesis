#!/bin/bash
#SBATCH --job-name=resnet-rank-confusions
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --output=logs/job-%j.out
#SBATCH --error=logs/job-%j.err
#
# Ranks ImageNet-1k classes by how often the two pretrained ResNet backbones
# (source: resnet18.a1_in1k, target: resnet18.tv_in1k) mistake them for the
# target class (TARGET_IDX in the script, default: garbage truck, idx 569) on
# the standard ImageNet VALIDATION split (DATA_ROOT in the script; 50
# imgs/class -- unseen by the pretrained models' training, so exhaustive
# enough without touching TRAIN). Writes two ranked CSVs (one per model,
# most-confused class first) to
# ckpts/resnet/rank_confusions/<target_name>_confusions_{source,target}.csv.
# See mthesis/run/run_rank_garbage_truck_confusions.py for the full writeup.
#
# Any extra CLI flag is forwarded, e.g. to sweep the full TRAIN split with a
# per-class cap instead of the default VALIDATION split (edit TARGET_IDX in
# the script to rank confusions for a different target class):
#   sbatch apptainer/resnet/run_rank_garbage_truck_confusions.slurm \
#       split_dir=/home/space/datasets/imagenet_torchvision/data/train max_per_class=200
#
# Needs: /home/space/datasets/imagenet_torchvision/data/val (shared ImageNet mirror)
# Submit with:  sbatch apptainer/resnet/run_rank_garbage_truck_confusions.slurm
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

# mthesis.* imports are absolute from the repo root; direnv is not active inside
# the container, so PYTHONPATH must be set explicitly. The shared ImageNet
# mirror lives outside $HOME, so it needs an explicit bind mount too.
apptainer run --nv \
    --bind /home/space/datasets/imagenet_torchvision:/home/space/datasets/imagenet_torchvision \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    "$CONTAINER" \
    python -m mthesis.run.run_rank_garbage_truck_confusions "$@"
