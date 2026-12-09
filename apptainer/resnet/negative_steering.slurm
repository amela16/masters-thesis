#!/bin/bash
#SBATCH --job-name=resnet-negative-steering
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000
#SBATCH --chdir=/home/amela16/mthesis
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Where negative steering goes: the ReLU right after the cut layer.
#
# For every vision-model pair, steer class, concept direction and alpha in
# -8..8, injects alpha * v after layer3 of the TARGET model and records how
# much of the signal the next stage's first ReLU clips away:
#   layer3_neg_fraction              negative share of the steered layer3 map
#                                    (baseline must be 0 -- layer3 is post-ReLU)
#   layer4_pre_relu_neg_fraction     negative share of layer4[0].act1's input
#   layer4_post_relu_zero_fraction   zero share of layer4[0].act1's output
# alongside the per-image steering metrics (rank_full / frac_full /
# rank_subset / frac_subset), so a flat negative alpha branch can be read as
# either "no causal effect" or "saturated before the classifier".
#
# Writes, per pair:
#   ckpts/resnet/<src>_<tgt>_<cut>_<cut>_<pool>/negative_steering.csv
# per vision model, named by the VISION_MODELS entry that produced it:
#   ckpts/resnet/negative_steering/negative_steering_layer<cut>_<pool>_<model>.csv
#   ckpts/resnet/negative_steering/negative_steering_layer<cut>_<pool>_<model>_summary.csv
# and combined over all pairs:
#   ckpts/resnet/negative_steering/negative_steering_layer<cut>_<pool>.csv
#   ckpts/resnet/negative_steering/negative_steering_layer<cut>_<pool>_summary.csv
#
# The combined pair is rewritten from scratch by every job, so it spans the
# VISION_MODELS of the LAST job only -- the per-model files are the ones that
# accumulate. Before submitting a second job over new pairs, split the sweep
# already on disk into per-model files, and stitch them back together after:
#   python test/split_negative_steering_sweep.py
#   python test/split_negative_steering_sweep.py --rebuild --overwrite
#
# Needs the stage-2 probes/maps (run_pipeline / run_train_cavs_affinemaps_resnet)
# for every pair; a pair whose checkpoints are missing is reported and skipped,
# not fatal. Also needs the shared ImageNet val set.
#
# Submit with:
#   sbatch apptainer/resnet/negative_steering.slurm            # all six pairs
#   sbatch --export=ALL,CUT_LAYER=2 apptainer/resnet/negative_steering.slurm
#   V=resnet18_robustness2,resnet34_robustness2,resnet50_robustness2
#   V="$V,resnet18_robustness4,resnet34_robustness4,resnet50_robustness4"
#   VISION_MODELS="$V" sbatch -J negsteer-a3 \
#       apptainer/resnet/negative_steering.slurm       # the six a3 <-> tv pairs
#   MAX_IMAGES=20 STEER_MAPS=ortho,ls sbatch -J negsteer-quick \
#       apptainer/resnet/negative_steering.slurm
#
# VISION_MODELS  comma-separated params/resnet/vision_model/<name>.yaml names
#                (default: the six below -- both roles of each depth of the
#                a1 <-> tv pairs). The a3 pairs are the robustness1..4 variants
#                of each depth: 1 = a3 -> a1, 2 = a3 -> tv, 3 = a1 -> a3,
#                4 = tv -> a3; they are not in the default because one job per
#                six pairs is what fits the 2h partition.
# CUT_LAYER      2 | 3 -- stage the vector is injected after (default 3). Must
#                match the run that fitted the probes/maps. 4 has no residual
#                stage after it, so there is nothing to saturate.
# STEER_MAPS     comma-separated map names to sweep (default: every fitted
#                map). v_T / vmean_T / v_T_random are always included.
# DIRECTIONS     explicit concept-vector keys (e.g. v_T,v_geo_ortho),
#                overriding STEER_MAPS
# STEER_CLASSES  comma-separated truck-confusion classes (default: all five)
# MAX_IMAGES     cap on images per steer class (default: all 50 val images)
# ALPHA_MAX      sweep -ALPHA_MAX..+ALPHA_MAX (default 8)
# ALPHA_STEP     alpha grid spacing (default 1)
# BATCH_SIZE     images per forward batch (default 100)
# PROBE_POOL / CLEAN_NEG_FRAC / NORMALIZE_A / PARAMS
#                select the ckpts subtree + extra_maps config, exactly as in
#                run_pipeline.slurm. PARAMS defaults to
#                params/resnet/vary_data_fix_models.json.
#
# NB: the comma-separated knobs (VISION_MODELS, STEER_MAPS, DIRECTIONS,
# STEER_CLASSES) must be set in the SUBMITTING shell -- --export splits its own
# list on commas, so only the first name would survive being passed there.
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
echo "Running on node: $(hostname)"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

VISION_MODELS="${VISION_MODELS:-resnet18,resnet18_robustness,resnet34,resnet34_robustness,resnet50,resnet50_robustness}"
CUT_LAYER="${CUT_LAYER:-}"
STEER_MAPS="${STEER_MAPS:-}"
DIRECTIONS="${DIRECTIONS:-}"
STEER_CLASSES="${STEER_CLASSES:-}"
MAX_IMAGES="${MAX_IMAGES:-}"
ALPHA_MAX="${ALPHA_MAX:-}"
ALPHA_STEP="${ALPHA_STEP:-}"
BATCH_SIZE="${BATCH_SIZE:-}"
PROBE_POOL="${PROBE_POOL:-}"
CLEAN_NEG_FRAC="${CLEAN_NEG_FRAC:-}"
NORMALIZE_A="${NORMALIZE_A:-}"
PARAMS="${PARAMS:-}"

# Boolean knobs are opt-in flags, so an empty value and an explicit 0/false/no
# must both mean "off" -- a bare [[ -n ]] test would turn NORMALIZE_A=0 ON.
bool_flag() {  # bool_flag <VAR NAME> <value> <key>
    case "${2,,}" in
        "" | 0 | false | no | off) : ;;
        1 | true | yes | on) ARGS+=("$3=true") ;;
        *) echo "ERROR: $1 must be 0 or 1 (got '$2')" >&2; exit 1 ;;
    esac
}

ARGS=("vision_model=[$VISION_MODELS]")
[[ -n "$CUT_LAYER" ]] && ARGS+=("cut_layer=$CUT_LAYER")
[[ -n "$STEER_MAPS" ]] && ARGS+=("steer_maps=[$STEER_MAPS]")
[[ -n "$DIRECTIONS" ]] && ARGS+=("directions=[$DIRECTIONS]")
[[ -n "$STEER_CLASSES" ]] && ARGS+=("steer_classes=[$STEER_CLASSES]")
[[ -n "$MAX_IMAGES" ]] && ARGS+=("max_images=$MAX_IMAGES")
[[ -n "$ALPHA_MAX" ]] && ARGS+=("alpha_max=$ALPHA_MAX")
[[ -n "$ALPHA_STEP" ]] && ARGS+=("alpha_step=$ALPHA_STEP")
[[ -n "$BATCH_SIZE" ]] && ARGS+=("batch_size=$BATCH_SIZE")
[[ -n "$PROBE_POOL" ]] && ARGS+=("probe_pool=$PROBE_POOL")
[[ -n "$CLEAN_NEG_FRAC" ]] && ARGS+=("clean_neg_frac=$CLEAN_NEG_FRAC")
[[ -n "$PARAMS" ]] && ARGS+=("params=$PARAMS")
bool_flag NORMALIZE_A "$NORMALIZE_A" normalize_a

# Preflight: catch a typo here rather than ~a minute into the container, after
# torch has imported and the GPU has been allocated.
IMAGENET_MIRROR="/home/space/datasets/imagenet_torchvision"
for variant in ${VISION_MODELS//,/ }; do
    variant_yaml="params/resnet/vision_model/${variant}.yaml"
    [[ -f "$variant_yaml" ]] \
        || { echo "ERROR: no such model variant: $variant_yaml" >&2; exit 1; }
done
[[ -z "$PARAMS" || -f "$PARAMS" ]] \
    || { echo "ERROR: no such params file: $PARAMS" >&2; exit 1; }
[[ -f "$CONTAINER" ]] \
    || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
[[ -d "$IMAGENET_MIRROR" ]] \
    || { echo "ERROR: ImageNet mirror missing: $IMAGENET_MIRROR" >&2; exit 1; }
echo "RESOLVED: python -m mthesis.run.resnet.run_negative_steering ${ARGS[*]}"

# mthesis.* imports are absolute from the repo root; direnv is not active inside
# the container, so PYTHONPATH must be set explicitly. The shared ImageNet val
# set lives outside $HOME, so it needs an explicit bind mount too. No /temp
# bind: this stage reads the ckpts probes/maps and images only, never the
# cached activation .h5 files.
apptainer run --nv \
    --bind "${IMAGENET_MIRROR}:${IMAGENET_MIRROR}" \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    "$CONTAINER" \
    python -m mthesis.run.resnet.run_negative_steering "${ARGS[@]}"
