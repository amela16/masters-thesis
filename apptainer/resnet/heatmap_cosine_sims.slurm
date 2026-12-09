#!/bin/bash
#SBATCH --job-name=resnet-heatmap-cosine-sims
#SBATCH --exclude=head023
#SBATCH --partition=cpu-2h
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000
#SBATCH --chdir=/home/amela16/mthesis
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Heatmap similarities against a reference head, recomputed from the
# heatmaps.npz files run_explainmethods_resnet (IG), run_shap_resnet (SHAP) or
# run_lrp_resnet (LRP) already saved (test/heatmap_cosine_sims_resnet.py).
# Same four scores as the pipeline's heatmap_cosine_sims.csv (src_vs_<head>):
# per-pixel / 16x16-pooled cosine and Spearman. No model, no images, no GPU.
#
# METHOD=ig (default) reads
#   ckpts/resnet/cleanneg1/*/explanations_ls-ortho-cond1-cond5-cond10-cond30/{v,vmean}/heatmaps.npz
# and writes next to each npz:
#   .../<family>/tgt_cosinesims_heatmaps.csv    tgt_vs_<head>  (src, identity, fwd_*, geo_*, rand)
#   .../<family>/rand_cosinesims_heatmaps.csv   rand_vs_<head> (src, tgt, identity, fwd_*, geo_*)
# METHOD=shap reads
#   ckpts/resnet/cleanneg1/*/shap_ls-ortho-cond1-cond5-cond10-cond30/{v,vmean}/heatmaps.npz
# and writes next to each npz:
#   .../<family>/src_cosinesim_shap.csv         src_vs_<head>
#   .../<family>/tgt_cosinesim_shap.csv         tgt_vs_<head>
#   .../<family>/random_cosinesim_shap.csv      rand_vs_<head>
# METHOD=lrp reads
#   ckpts/resnet/cleanneg1/*/lrp_ls-ortho-cond1-cond5-cond10-cond30/{v,vmean}/heatmaps.npz
# and writes next to each npz:
#   .../<family>/src_cosinesim_lrp.csv          src_vs_<head>
#   .../<family>/tgt_cosinesim_lrp.csv          tgt_vs_<head>
#   .../<family>/random_cosinesim_lrp.csv       rand_vs_<head>
#
# Submit with:
#   sbatch apptainer/resnet/heatmap_cosine_sims.slurm
#   METHOD=shap sbatch apptainer/resnet/heatmap_cosine_sims.slurm
#   METHOD=lrp sbatch apptainer/resnet/heatmap_cosine_sims.slurm
#   REFS=rand sbatch apptainer/resnet/heatmap_cosine_sims.slurm      # only the rand CSV
#   NPZ=ckpts/resnet/cleanneg1/<pair>/<expl>/v/heatmaps.npz \
#       sbatch apptainer/resnet/heatmap_cosine_sims.slurm
#
# METHOD    ig, shap or lrp (default ig); sets the EXPL_DIR default and CSV names
# NPZ       comma-separated heatmaps.npz paths (default: every run under
#           ROOT/*/EXPL_DIR/<family>)
# ROOT      runs root (default ckpts/resnet/cleanneg1)
# EXPL_DIR  explanations subdir per run (default per METHOD, see above)
# FAMILIES  comma-separated concept-vector families (default v,vmean)
# REFS      comma-separated reference heads (default all of METHOD: tgt,rand
#           for ig, src,tgt,rand for shap and lrp)
#
# NB: set the comma-separated knobs (NPZ, FAMILIES, REFS) in the SUBMITTING
# shell -- --export splits its own list on commas.
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
echo "Running on node: $(hostname)"
mkdir -p logs

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

METHOD="${METHOD:-ig}"
NPZ="${NPZ:-}"
ROOT="${ROOT:-}"
EXPL_DIR="${EXPL_DIR:-}"
FAMILIES="${FAMILIES:-}"
REFS="${REFS:-}"

# The script takes space-separated lists (nargs); split the comma knobs.
ARGS=(--method "$METHOD")
[[ -n "$NPZ" ]] && ARGS+=(${NPZ//,/ })
[[ -n "$ROOT" ]] && ARGS+=(--root "$ROOT")
[[ -n "$EXPL_DIR" ]] && ARGS+=(--expl-dir "$EXPL_DIR")
[[ -n "$FAMILIES" ]] && ARGS+=(--families ${FAMILIES//,/ })
[[ -n "$REFS" ]] && ARGS+=(--refs ${REFS//,/ })

for path in ${NPZ//,/ }; do
    [[ -f "$path" ]] || { echo "ERROR: no such npz: $path" >&2; exit 1; }
done
[[ -z "$ROOT" || -d "$ROOT" ]] \
    || { echo "ERROR: no such root: $ROOT" >&2; exit 1; }
[[ -f "$CONTAINER" ]] \
    || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
echo "RESOLVED: python -m test.heatmap_cosine_sims_resnet ${ARGS[*]}"

apptainer run \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    "$CONTAINER" \
    python -m test.heatmap_cosine_sims_resnet "${ARGS[@]}"
