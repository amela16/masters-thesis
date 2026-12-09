#!/bin/bash
#SBATCH --job-name=resnet-cos-trucks-hist
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000
#SBATCH --chdir=/home/amela16/mthesis
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Histogram of cos(concept vector, w_<truck class>) for the a1 <-> tv pairs of
# ResNet-18/34/50 (test/plot_histogram_cosinesim_conceptvec_wdirection.py).
#
# Vectors (layer 4): v_T, vmean_T and {v,vmean}_fwd_<map> for map in
# ortho,ls,cond1,cond5,cond10,cond30,random, each compared against the five truck rows of the
# TARGET model's fc.weight (TRUCK_CLASSES_WNID: garbage truck 569, tow truck
# 864, fire engine 555, pickup 717, moving van 675), plus the source-native
# v_S / vmean_S against the SOURCE model's own fc.
#
# Writes into one folder (default
# ckpts/resnet/fc_cosine/truck_direction_histograms/):
#   cos_trucks_<vision_model>.png   grouped bars, one group per concept vector
#   cos_trucks_all_pairs.png        every pair in one figure
#   cos_trucks_source.png           v_S / vmean_S against the source fc
#   cos_trucks_long.csv             the plotted numbers, long format
#
# Needs the layer-4 stage-2 probes/maps (run_pipeline with CUT_LAYER=4) and the
# pretrained timm weights; no images, no GPU work. A pair whose probes or
# ls/ortho maps are missing is reported and skipped; a missing cond/random
# map only drops that map's vectors.
#
# Submit with:
#   sbatch apptainer/resnet/histogram_cosinesim_trucks.slurm   # all 6 a1<->tv pairs
#   VISION_MODELS=resnet18,resnet18_robustness \
#       sbatch apptainer/resnet/histogram_cosinesim_trucks.slurm
#
# VISION_MODELS  comma-separated params/resnet/vision_model/<name>.yaml names
#                (default: resnet{18,34,50} = a1 -> tv and
#                resnet{18,34,50}_robustness = tv -> a1)
# MAPS           comma-separated map names (default ortho,ls,cond1,cond5,cond10,cond30,random)
# CLEAN_NEG_FRAC clean-negative share of the probe pool (default 1.0, the
#                '_cleanneg1' layer-4 runs)
# OUT_DIR        folder for the CSV and every PNG
# PROBE_POOL / NORMALIZE_A / PARAMS
#                select the ckpts subtree + extra_maps config, exactly as in
#                run_pipeline.slurm. PARAMS defaults to
#                params/resnet/vary_data_fix_models.json.
#
# NB: set the comma-separated knobs (VISION_MODELS, MAPS) in the SUBMITTING
# shell -- --export splits its own list on commas.
set -euo pipefail

REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
echo "Running on node: $(hostname)"
mkdir -p logs

CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

VISION_MODELS="${VISION_MODELS:-}"
MAPS="${MAPS:-}"
CLEAN_NEG_FRAC="${CLEAN_NEG_FRAC:-}"
PROBE_POOL="${PROBE_POOL:-}"
NORMALIZE_A="${NORMALIZE_A:-}"
PARAMS="${PARAMS:-}"
OUT_DIR="${OUT_DIR:-}"

bool_flag() {  # bool_flag <VAR NAME> <value> <flag>
    case "${2,,}" in
        "" | 0 | false | no | off) : ;;
        1 | true | yes | on) ARGS+=("$3") ;;
        *) echo "ERROR: $1 must be 0 or 1 (got '$2')" >&2; exit 1 ;;
    esac
}

ARGS=()
[[ -n "$VISION_MODELS" ]] && ARGS+=(--vision-model "$VISION_MODELS")
[[ -n "$MAPS" ]] && ARGS+=(--maps "$MAPS")
[[ -n "$CLEAN_NEG_FRAC" ]] && ARGS+=(--clean-neg-frac "$CLEAN_NEG_FRAC")
[[ -n "$PROBE_POOL" ]] && ARGS+=(--probe-pool "$PROBE_POOL")
[[ -n "$PARAMS" ]] && ARGS+=(--params "$PARAMS")
[[ -n "$OUT_DIR" ]] && ARGS+=(--out-dir "$OUT_DIR")
bool_flag NORMALIZE_A "$NORMALIZE_A" --normalize-a

for variant in ${VISION_MODELS//,/ }; do
    [[ -f "params/resnet/vision_model/${variant}.yaml" ]] \
        || { echo "ERROR: no such model variant: $variant" >&2; exit 1; }
done
[[ -z "$PARAMS" || -f "$PARAMS" ]] \
    || { echo "ERROR: no such params file: $PARAMS" >&2; exit 1; }
[[ -f "$CONTAINER" ]] \
    || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
echo "RESOLVED: python test/plot_histogram_cosinesim_conceptvec_wdirection.py ${ARGS[*]}"

apptainer run --nv \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    --env MPLBACKEND=Agg \
    "$CONTAINER" \
    python test/plot_histogram_cosinesim_conceptvec_wdirection.py "${ARGS[@]}"
