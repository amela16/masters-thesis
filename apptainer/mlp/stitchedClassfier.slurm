#!/bin/bash
#SBATCH --job-name=mlp-stitched-classifier
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# IG / GradientShap / LRP heatmaps of diff-of-means probes stitched onto the
# Clever Hans MLPs, for zero_vs_one and loop_vs_noloop, layer 2 and layer 3:
#   src        source front + vmean_S
#   tgt        target front + vmean_T
#   fwd_<map>  target front + vmean_S forward-transferred through A_<map>
#   geo_<map>  target front + vmean_S geometry-transferred through A_<map>
# for map in ortho, ls and the extra maps of the config (cond1/5/10/30, random,
# identity), on stamped test images and the blank stamped image.
#
#   -> ckpts/mlp/<pair>/<concept>/clever_hans_idx{2,3}/stitched_classifier/
#        run_<i>_heatmaps.npz, run_<i>_{fwd,geo}_{ig,shap,lrp}.png
#
# Needs the Clever Hans models, probes and maps (apptainer/mlp/clever_hans.slurm).
#
# CONCEPT  zero_vs_one, loop_vs_noloop or all (default all)
# IDXS     layer configs to run, space separated (default "2 3")
# FORCE    set to 1 to recompute over cached results
#
# Submit with:  sbatch apptainer/mlp/stitchedClassfier.slurm
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

CONCEPT="${CONCEPT:-all}"
IDXS="${IDXS:-2 3}"
FORCE="${FORCE:-}"

OVERWRITE=()
case "${FORCE,,}" in
    "" | 0 | false | no | off) : ;;
    1 | true | yes | on) OVERWRITE=(overwrite=true) ;;
    *) echo "ERROR: FORCE must be 0 or 1 (got '$FORCE')" >&2; exit 1 ;;
esac

for idx in $IDXS; do
    echo "=== stitched classifier heatmaps, layer ${idx} config ==="
    apptainer run --nv \
        --env PYTHONPATH="$REPO_ROOT" \
        --env PYTHONUNBUFFERED=1 \
        "$CONTAINER" \
        python -m mthesis.run.mlp.run_stitched_classifier_mlp \
        params_path="params/mlp/clever_hans_idx${idx}.json" experiment="$CONCEPT" \
        ${OVERWRITE[@]+"${OVERWRITE[@]}"}
done
