#!/bin/bash
#SBATCH --job-name=resnet-plot-heatmap-change
#SBATCH --exclude=head023
#SBATCH --partition=cpu-2h
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16000
#SBATCH --chdir=/home/amela16/mthesis
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Heatmap change 1 - cos(steered, unsteered) against the steering strength s in [-1, 1] (unit
# direction u) from the saved steered heatmaps (test/plot_heatmap_change_resnet.py): one panel,
# s < 0 on watermarked and s >= 0 on clean images, one line per direction.
# Display only -- no model, no images, no GPU.
#
# Reads:
#   ckpts/resnet/cleanneg1/<PAIR>/steered_heatmaps_<method>/<explain_class>/heatmaps.npz
# Writes next to it:
#   heatmap_change.csv, heatmap_change.png
#
# Submit with:
#   sbatch apptainer/resnet/plot_heatmap_change.slurm
#   METHODS=lrp EXPLAIN_CLASSES=garbage_truck sbatch apptainer/resnet/plot_heatmap_change.slurm
#
# PAIR             pair folder (default resnet18.a1_in1k_resnet18.tv_in1k_3_3_cleanneg1)
# METHODS          comma-separated lrp,ig,shap (default lrp,ig)
# EXPLAIN_CLASSES  comma-separated explained logits (default garbage_truck,tow_truck,pickup,
#                  fire_engine,moving_van); folders without heatmaps.npz are skipped
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "Running on node: $(hostname)"
mkdir -p logs

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

PAIR="${PAIR:-resnet18.a1_in1k_resnet18.tv_in1k_3_3_cleanneg1}"
METHODS="${METHODS:-lrp,ig}"
EXPLAIN_CLASSES="${EXPLAIN_CLASSES:-garbage_truck,tow_truck,pickup,fire_engine,moving_van}"

[[ -f "$CONTAINER" ]] || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }

DIRS=()
for method in ${METHODS//,/ }; do
    for cls in ${EXPLAIN_CLASSES//,/ }; do
        dir="ckpts/resnet/cleanneg1/$PAIR/steered_heatmaps_$method/$cls"
        if [[ -f "$dir/heatmaps.npz" ]]; then DIRS+=("$dir"); else echo "WARNING: skipping, no $dir/heatmaps.npz" >&2; fi
    done
done

(( ${#DIRS[@]} )) || { echo "ERROR: no heatmaps.npz found" >&2; exit 1; }
echo "RESOLVED: python -m test.plot_heatmap_change_resnet ${DIRS[*]}"
apptainer run \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    --env MPLBACKEND=Agg \
    "$CONTAINER" \
    python -m test.plot_heatmap_change_resnet "${DIRS[@]}"
