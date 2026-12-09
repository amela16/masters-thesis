#!/bin/bash
#SBATCH --job-name=resnet-fc-cosine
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
# Cosine similarity between the layer-4 concept vectors and the garbage-truck
# row (569) of the TARGET model's classifier weight fc.weight (1000 x C).
#
# Vectors: v_T, vmean_T, {v,vmean}_{fwd,geo}_<map> for map in
# ortho,ls,cond1,cond5,cond10,cond30,random, and v_T_random. Besides cos_sim, each row has the
# rank of class 569 among all 1000 fc rows by that cosine and the most aligned
# class, and the rank of 569 among the truck classes only (TRUCK_SUBSET_IDX:
# garbage/tow truck, fire engine, pickup, moving van) as subset_rank.
#
# Writes, per pair:
#   ckpts/resnet/<src>_<tgt>_4_4_<pool>/fc_cosine_garbage_truck.csv
# and combined over all pairs:
#   ckpts/resnet/fc_cosine/fc_cosine_garbage_truck_layer4_<pool>.csv
# plus the same for the source-native v_S, vmean_S against the SOURCE model's
# fc.weight row 569:
#   ckpts/resnet/<src>_<tgt>_4_4_<pool>/fc_cosine_garbage_truck_source.csv
#   ckpts/resnet/fc_cosine/fc_cosine_garbage_truck_source_layer4_<pool>.csv
#
# Needs the layer-4 stage-2 probes/maps (run_pipeline with CUT_LAYER=4) and
# the pretrained timm weights; no images, no GPU work. A pair whose probes or
# ls/ortho maps are missing is reported and skipped; a missing cond/random
# map only drops that map's vectors.
#
# Submit with:
#   sbatch apptainer/resnet/fc_cosine_garbage_truck.slurm        # all 18 pairs
#   VISION_MODELS=resnet18,resnet34,resnet50 \
#       sbatch apptainer/resnet/fc_cosine_garbage_truck.slurm
#
# VISION_MODELS  comma-separated params/resnet/vision_model/<name>.yaml names
#                (default: all 18 -- resnet{18,34,50}{,_robustness,_robustness1..4}:
#                base = a1 -> tv, robustness = tv -> a1, 1 = a3 -> a1,
#                2 = a3 -> tv, 3 = a1 -> a3, 4 = tv -> a3)
# MAPS           comma-separated map names (default ortho,ls,cond1,cond5,cond10,cond30,random)
# CLEAN_NEG_FRAC clean-negative share of the probe pool (default 1.0, the
#                '_cleanneg1' layer-4 runs)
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

bool_flag() {  # bool_flag <VAR NAME> <value> <key>
    case "${2,,}" in
        "" | 0 | false | no | off) : ;;
        1 | true | yes | on) ARGS+=("$3=true") ;;
        *) echo "ERROR: $1 must be 0 or 1 (got '$2')" >&2; exit 1 ;;
    esac
}

ARGS=()
[[ -n "$VISION_MODELS" ]] && ARGS+=("vision_model=[$VISION_MODELS]")
[[ -n "$MAPS" ]] && ARGS+=("maps=[$MAPS]")
[[ -n "$CLEAN_NEG_FRAC" ]] && ARGS+=("clean_neg_frac=$CLEAN_NEG_FRAC")
[[ -n "$PROBE_POOL" ]] && ARGS+=("probe_pool=$PROBE_POOL")
[[ -n "$PARAMS" ]] && ARGS+=("params=$PARAMS")
bool_flag NORMALIZE_A "$NORMALIZE_A" normalize_a

for variant in ${VISION_MODELS//,/ }; do
    [[ -f "params/resnet/vision_model/${variant}.yaml" ]] \
        || { echo "ERROR: no such model variant: $variant" >&2; exit 1; }
done
[[ -z "$PARAMS" || -f "$PARAMS" ]] \
    || { echo "ERROR: no such params file: $PARAMS" >&2; exit 1; }
[[ -f "$CONTAINER" ]] \
    || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
echo "RESOLVED: python -m mthesis.run.resnet.run_fc_cosine_garbage_truck ${ARGS[*]}"

apptainer run --nv \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    "$CONTAINER" \
    python -m mthesis.run.resnet.run_fc_cosine_garbage_truck "${ARGS[@]}"
