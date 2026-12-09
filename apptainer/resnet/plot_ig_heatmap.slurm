#!/bin/bash
#SBATCH --job-name=resnet-plot-ig-heatmap
#SBATCH --exclude=head023
#SBATCH --partition=cpu-2h
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8000
#SBATCH --chdir=/home/amela16/mthesis
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Re-plot the ResNet IG heatmaps from the heatmaps.npz files that
# run_explainmethods_resnet already saved (test/plot_ig_heatmaps_resnet.py):
# smoothed |attribution| over a grayscale copy of the image, percentile color
# limit, watermark box outlined, pixels outside the center crop grayed out.
# Display only -- no model, no images, no GPU.
#
# Reads, by default:
#   ckpts/resnet/cleanneg1/*/explanations_ls-ortho-cond1-cond5-cond10-cond30/{v,vmean}/heatmaps.npz
# Writes one figure per image next to each npz:
#   .../<family>/heatmaps_viz/img<id>.png
#
# Submit with:
#   sbatch apptainer/resnet/plot_ig_heatmap.slurm
#   HEADS=all sbatch apptainer/resnet/plot_ig_heatmap.slurm     # every saved head
#   HEADS=src,tgt,fwd_ortho sbatch apptainer/resnet/plot_ig_heatmap.slurm
#   IMAGES=3,17 sbatch apptainer/resnet/plot_ig_heatmap.slurm     # only images 3 and 17
#   NPZ=ckpts/resnet/cleanneg1/<pair>/<expl>/v/heatmaps.npz \
#       sbatch apptainer/resnet/plot_ig_heatmap.slurm
#
# NPZ         comma-separated heatmaps.npz paths (default: every run under
#             ROOT/*/EXPL_DIR/<family>)
# ROOT        runs root (default ckpts/resnet/cleanneg1)
# EXPL_DIR    explanations subdir per run
#             (default explanations_ls-ortho-cond1-cond5-cond10-cond30)
# FAMILIES    comma-separated concept-vector families (default v,vmean)
# HEADS       comma-separated subset/order of heads to show, or 'all' for every
#             saved head (default: src,tgt, the forward-map heads fwd_ls,
#             fwd_ortho,fwd_cond1,fwd_cond5,fwd_cond10,fwd_cond30, identity,rand);
#             names: src, tgt, fwd_<map>, geo_<map>, identity, rand. A listed
#             head the npz does not have is left out of the figure.
# IMAGES      comma-separated image ids to plot (default: all)
# SIGMA       Gaussian smoothing in pixels (default 4.0)
# PCT         per-panel color-limit percentile (default 99.0)
# ALPHA       heatmap opacity over the image (default 0.65)
# OUT_SUBDIR  output subdir next to each npz (default heatmaps_viz)
#
# NB: set the comma-separated knobs (NPZ, FAMILIES, HEADS, IMAGES) in the
# SUBMITTING shell -- --export splits its own list on commas.
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
echo "Running on node: $(hostname)"
mkdir -p logs

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

NPZ="${NPZ:-}"
ROOT="${ROOT:-}"
EXPL_DIR="${EXPL_DIR:-}"
FAMILIES="${FAMILIES:-}"
HEADS="${HEADS:-src,tgt,fwd_ls,fwd_ortho,fwd_cond1,fwd_cond5,fwd_cond10,fwd_cond30,identity,rand}"
IMAGES="${IMAGES:-}"
SIGMA="${SIGMA:-}"
PCT="${PCT:-}"
ALPHA="${ALPHA:-}"
OUT_SUBDIR="${OUT_SUBDIR:-}"

# The script takes space-separated lists (nargs); split the comma knobs.
ARGS=()
[[ -n "$NPZ" ]] && ARGS+=(${NPZ//,/ })
[[ -n "$ROOT" ]] && ARGS+=(--root "$ROOT")
[[ -n "$EXPL_DIR" ]] && ARGS+=(--expl-dir "$EXPL_DIR")
[[ -n "$FAMILIES" ]] && ARGS+=(--families ${FAMILIES//,/ })
[[ "$HEADS" != all ]] && ARGS+=(--heads ${HEADS//,/ })
[[ -n "$IMAGES" ]] && ARGS+=(--images ${IMAGES//,/ })
[[ -n "$SIGMA" ]] && ARGS+=(--sigma "$SIGMA")
[[ -n "$PCT" ]] && ARGS+=(--pct "$PCT")
[[ -n "$ALPHA" ]] && ARGS+=(--alpha "$ALPHA")
[[ -n "$OUT_SUBDIR" ]] && ARGS+=(--out-subdir "$OUT_SUBDIR")

for path in ${NPZ//,/ }; do
    [[ -f "$path" ]] || { echo "ERROR: no such npz: $path" >&2; exit 1; }
done
[[ -z "$ROOT" || -d "$ROOT" ]] \
    || { echo "ERROR: no such root: $ROOT" >&2; exit 1; }
[[ -f "$CONTAINER" ]] \
    || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
echo "RESOLVED: python test/plot_ig_heatmaps_resnet.py ${ARGS[*]}"

apptainer run \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    --env MPLBACKEND=Agg \
    "$CONTAINER" \
    python test/plot_ig_heatmaps_resnet.py "${ARGS[@]}"
