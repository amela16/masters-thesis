#!/bin/bash
#SBATCH --job-name=resnet-plot-transfer-cosines
#SBATCH --exclude=head023
#SBATCH --partition=cpu-2h
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16000
#SBATCH --chdir=/home/amela16/mthesis
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Bar plots of the forward transfer under A_ortho, A_ls, A_random and A_identity
# (test/plot_transfer_cosines_resnet.py), one set per ckpt folder:
#   vector_cosines.png   cos(v_T, A v_S) and cos(vmean_T, A vmean_S)
#   heatmap_cosines_<family>.png
#                        IG / GradientShap / LRP heatmap cosine of the stitched A <family>_S head
#                        vs the target model with <family>_T and vs the source model with <family>_S
# Display only: no model, no images, no GPU. Missing ckpt folders are skipped, heads that were
# never explained (fwd_random by default) are drawn as "not run".
#
# Reads:
#   ckpts/resnet/cleanneg1/<PAIR>/cosine_sim.csv
#   ckpts/resnet/cleanneg1/<PAIR>/{explanations,shap,lrp}_*/<family>/heatmaps.npz
# Writes:
#   ckpts/resnet/cleanneg1/<PAIR>/transfer_cosines/{vector_cosines,heatmap_cosines_<family>}.{csv,png}
#
# Submit with:
#   sbatch apptainer/resnet/plot_transfer_cosines.slurm
#   PAIRS=all sbatch apptainer/resnet/plot_transfer_cosines.slurm
#   PAIRS=resnet34.a1_in1k_resnet34.tv_in1k_4_4_cleanneg1 FAMILY=v sbatch apptainer/resnet/plot_transfer_cosines.slurm
#
# PAIRS   comma-separated pair folders under ckpts/resnet/cleanneg1, or "all" for every size,
#         direction and cut layer 3/4 (default resnet18.a1_in1k_resnet18.tv_in1k_3_3_cleanneg1)
# FAMILY  vmean (default) | v -- concept heads of the heatmap plot
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "Running on node: $(hostname)"
mkdir -p logs

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"
ROOT="ckpts/resnet/cleanneg1"

PAIRS="${PAIRS:-resnet18.a1_in1k_resnet18.tv_in1k_3_3_cleanneg1}"
FAMILY="${FAMILY:-vmean}"

if [[ "$PAIRS" == all ]]; then
    PAIRS=""
    for layer in 3 4; do
        for size in resnet18 resnet34 resnet50; do
            PAIRS+="${size}.a1_in1k_${size}.tv_in1k_${layer}_${layer}_cleanneg1,"
            PAIRS+="${size}.tv_in1k_${size}.a1_in1k_${layer}_${layer}_cleanneg1,"
        done
    done
fi

[[ -f "$CONTAINER" ]] || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }

DIRS=()
for pair in ${PAIRS//,/ }; do
    dir="$ROOT/$pair"
    if [[ -f "$dir/cosine_sim.csv" ]]; then DIRS+=("$dir"); else echo "WARNING: skipping, no $dir/cosine_sim.csv" >&2; fi
done

(( ${#DIRS[@]} )) || { echo "ERROR: none of the ckpt folders exist" >&2; exit 1; }
echo "RESOLVED: python -m test.plot_transfer_cosines_resnet --family $FAMILY ${DIRS[*]}"
apptainer run \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    --env MPLBACKEND=Agg \
    "$CONTAINER" \
    python -m test.plot_transfer_cosines_resnet --family "$FAMILY" "${DIRS[@]}"
