#!/bin/bash
#SBATCH --job-name=transfer-pipeline
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --chdir=/home/amela16/mthesis
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# ARCH          mlp | resnet
# MODEL_VARIANT name of a params/<ARCH>/vision_model/<name>.yaml file
#               mlp: mlp_128_64_32 | mlp_64_32_16_robustness | mlp_256_128_64_robustness
#               resnet: resnet18 | resnet34 | resnet50 (source a1_in1k -> target
#               tv_in1k) and resnet18_robustness | resnet34_robustness |
#               resnet50_robustness (the same pair with the roles swapped)
# CONCEPT       mlp: zero_vs_one | loop_vs_noloop | all;  resnet: watermark
# PARAMS        config JSON: seeds/layers (MLP) or extra_maps hyperparameters
#               (ResNet); defaults to params/<ARCH>/vary_data_fix_models.json.
#               An MLP config with "models_from" copies the trained models of
#               that run folder instead of training, e.g.
#               params/mlp/vary_data_fix_models_idx3.json reuses ckpts/mlp_idx2
#               for whichever MODEL_VARIANT pair is run
# ADD_ARTIFACT  set to 1 to stamp the CleverHans square (MLP only)
# NORMALIZE_A   set to 1 to fit A (ls/ortho/cond) on L2-row-
#               normalized activations instead of raw ones (map-fitting
#               stage(s) only -- see mthesis.run.run_pipeline's docstring)
# CUT_LAYER     ResNet only: 2 | 3 | 4 -- stage to cut source / graft onto
#               target at (default 3). Baked into every activation/checkpoint
#               path, so different cut layers never overwrite each other.
# PROBE_POOL    ResNet only: coverage (default) | image -- which concept the
#               probe's two classes encode. coverage: watermark-covered vs
#               uncovered tokens. image: random tokens of the stamped image vs
#               random tokens of the clean image.
# CLEAN_NEG_FRAC  ResNet only, PROBE_POOL=coverage: share of the negative
#               tokens drawn from random positions of the CLEAN copy of the
#               image instead of from uncovered positions of the stamped one.
#               1.0 = every negative comes from a clean image (default);
#               0 = all negatives from uncovered stamped tokens (_coverage).
# EVAL_PROBE_POOL / EVAL_CLEAN_NEG_FRAC
#               ResNet only: pool for the held-out eval activations, set
#               independently of the training pool (default: follow it). Pin
#               these to the same values across runs so their ROC-AUCs are
#               measured against identical negatives and stay comparable.
# CV_CLASSES    ResNet only: garbage_truck (default) | trucks -- images the
#               probe is trained and evaluated (ROC-AUC) on. trucks adds every
#               other class of TRUCK_CLASSES_WNID (unfiltered ImageNet
#               train/val, capped at the garbage-truck count each) and writes
#               to <pool>_trucks folders, apart from the garbage-truck runs.
#
# STEER_MAPS    ResNet only: comma-separated map names whose transferred
#               vectors get a causal alpha sweep (default: every fitted map).
#               The sweep costs one forward pass per (vector, alpha, image),
#               so a long extra_maps block multiplies stage 3's runtime. The
#               ROC-AUC / cosine / A-diagnostics tables cover every fitted map
#               either way, so restricting this only drops steering curves.
#               Set it in the submitting shell, not inside --export: that list
#               is comma-separated too and would swallow all but the first name.
#
# The training pool names itself in the checkpoint directory, and every run of
# one pool is grouped in that pool's folder:
#   ckpts/resnet/<pool>/<source>_<target>_<src cut>_<tgt cut>_<pool>
#   <pool> = coverage | cleanneg<frac> | image   (e.g. ckpts/resnet/cleanneg1/...)
# EXPLAIN_MAPS  ResNet only: comma-separated map names the explain-methods
#               stage explains (default: every fitted map); fewer heads keep
#               the img<i>_*.png rows readable. Written to explanations_<maps>/.
#               Like STEER_MAPS, set it in the submitting shell, not in --export:
# EXPLAIN_RULES ResNet only: fwd | geo | fwd,geo (default) -- transfer rules
#               the explain-methods stage explains. A single rule is appended
#               to the folder name, e.g. explanations_<maps>_fwd/.
# EXPLAIN_REFS  ResNet only: reference heads src,tgt,identity,rand (default) or none --
#               set none to plot only the transferred heads.
#   EXPLAIN_MAPS=ortho,ls,cond1 \
#   sbatch -J rn18-explain --export=ALL,ARCH=resnet,MODEL_VARIANT=resnet18,EXPLAIN_RULES=fwd,ONLY=explainmethods \
#          apptainer/run_pipeline.slurm
# ALPHA_MAX     ResNet only: largest |alpha| of the target-model steering
#               sweep (default 149). Alpha is a raw distance in the target's
#               activation space, so scale it by the target's rms_norm in
#               ckpts/resnet/activation_size/activation_size.csv, e.g.
#               ALPHA_MAX=10*rms_norm_T to plot with --alpha-norm rms_norm
#               alpha_max=10. Pair with ONLY=run_metrics_resnet to rerun
#               just the metrics stage.
# FORCE_REGEN_A ResNet only: set to 1 to re-extract the affine-map (A)
#               activations even when this node already holds a complete file
#               for the model pair and cut layer. A does not depend on the
#               probe pool, so it is reused across pools by default.
# PREPROCESSING ResNet only: native (default) | tv -- tv gives source and
#               target tv_in1k's resize 256 bilinear + crop 224, so their token
#               grids cover the same pixels. Writes to ckpts/resnet_tvprep/ and
#               /temp/..._tvprep, apart from the native runs.
# ONLY          run only stages whose module name contains this substring
# OVERWRITE     set to 1 to rerun stages that have a cached result
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
echo "Running on node: $(hostname)"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

ARCH="${ARCH:-mlp}"
MODEL_VARIANT="${MODEL_VARIANT:-}"
CONCEPT="${CONCEPT:-}"
PARAMS="${PARAMS:-}"
ADD_ARTIFACT="${ADD_ARTIFACT:-}"
NORMALIZE_A="${NORMALIZE_A:-}"
CUT_LAYER="${CUT_LAYER:-}"
PROBE_POOL="${PROBE_POOL:-}"
CLEAN_NEG_FRAC="${CLEAN_NEG_FRAC:-}"
EVAL_PROBE_POOL="${EVAL_PROBE_POOL:-}"
EVAL_CLEAN_NEG_FRAC="${EVAL_CLEAN_NEG_FRAC:-}"
CV_CLASSES="${CV_CLASSES:-}"
STEER_MAPS="${STEER_MAPS:-}"
EXPLAIN_MAPS="${EXPLAIN_MAPS:-}"
EXPLAIN_RULES="${EXPLAIN_RULES:-}"
EXPLAIN_REFS="${EXPLAIN_REFS:-}"
ALPHA_MAX="${ALPHA_MAX:-}"
FORCE_REGEN_A="${FORCE_REGEN_A:-}"
PREPROCESSING="${PREPROCESSING:-native}"
ONLY="${ONLY:-}"
OVERWRITE="${OVERWRITE:-}"

# Boolean knobs are opt-in, so an empty value and an explicit 0/false/no
# must both mean "off": a bare [[ -n ]] test would turn NORMALIZE_A=0 ON.
bool_flag() {  # bool_flag <VAR NAME> <value> <key>
    case "${2,,}" in
        "" | 0 | false | no | off) : ;;
        1 | true | yes | on) ARGS+=("$3=true") ;;
        *) echo "ERROR: $1 must be 0 or 1 (got '$2')" >&2; exit 1 ;;
    esac
}

# Comma-separated knobs become hydra lists; "none" is the empty list.
list_arg() {  # list_arg <key> <a,b,...|none>
    [[ -z "$2" ]] && return
    if [[ "$2" == none ]]; then ARGS+=("$1=[]"); else ARGS+=("$1=[$2]"); fi
}

ARGS=("arch=$ARCH")
[[ -n "$MODEL_VARIANT" ]] && ARGS+=("model_variant=$MODEL_VARIANT")
[[ -n "$CONCEPT" ]] && ARGS+=("concept=$CONCEPT")
[[ -n "$PARAMS" ]] && ARGS+=("params_path=$PARAMS")
bool_flag ADD_ARTIFACT "$ADD_ARTIFACT" add_artifact
bool_flag NORMALIZE_A "$NORMALIZE_A" normalize_a
[[ -n "$CUT_LAYER" ]] && ARGS+=("cut_layer=$CUT_LAYER")
[[ -n "$PROBE_POOL" ]] && ARGS+=("probe_pool=$PROBE_POOL")
[[ -n "$CLEAN_NEG_FRAC" ]] && ARGS+=("clean_neg_frac=$CLEAN_NEG_FRAC")
[[ -n "$EVAL_PROBE_POOL" ]] && ARGS+=("eval_probe_pool=$EVAL_PROBE_POOL")
[[ -n "$EVAL_CLEAN_NEG_FRAC" ]] && ARGS+=("eval_clean_neg_frac=$EVAL_CLEAN_NEG_FRAC")
[[ -n "$CV_CLASSES" ]] && ARGS+=("cv_classes=$CV_CLASSES")
list_arg steer_maps "$STEER_MAPS"
list_arg explain_maps "$EXPLAIN_MAPS"
list_arg explain_rules "$EXPLAIN_RULES"
list_arg explain_refs "$EXPLAIN_REFS"
[[ -n "$ALPHA_MAX" ]] && ARGS+=("alpha_max=$ALPHA_MAX")
bool_flag FORCE_REGEN_A "$FORCE_REGEN_A" force_regen_a
[[ -n "$ONLY" ]] && ARGS+=("only=$ONLY")
bool_flag OVERWRITE "$OVERWRITE" overwrite

# ImageNet mirror + /temp scratch only exist (and are only needed) for ResNet.
IMAGENET_MIRROR="/home/space/datasets/imagenet_torchvision"
BINDS=()
if [[ "$ARCH" == "resnet" ]]; then
    BINDS+=(
        --bind /temp
        --bind "${IMAGENET_MIRROR}:${IMAGENET_MIRROR}"
    )
fi

# Preflight: catch a typo here rather than ~a minute into the container, after
# torch has imported and the GPU has been allocated. --export=ALL also drags
# the submitting shell's environment in, so print what actually got resolved.
[[ "$ARCH" == "mlp" || "$ARCH" == "resnet" ]] \
    || { echo "ERROR: ARCH must be mlp or resnet (got '$ARCH')" >&2; exit 1; }
if [[ -n "$MODEL_VARIANT" ]]; then
    # MLP accepts src:tgt; both halves must name a real config.
    for variant in ${MODEL_VARIANT//:/ }; do
        variant_yaml="params/${ARCH}/vision_model/${variant}.yaml"
        [[ -f "$variant_yaml" ]] \
            || { echo "ERROR: no such model variant: $variant_yaml" >&2; exit 1; }
    done
fi
[[ -z "$PARAMS" || -f "$PARAMS" ]] \
    || { echo "ERROR: no such params file: $PARAMS" >&2; exit 1; }
# STEER_MAPS names are checked against the maps actually fitted for the run,
# inside run_metrics_resnet. Only the arch guard belongs here.
[[ -z "$STEER_MAPS" || "$ARCH" == "resnet" ]] \
    || { echo "ERROR: STEER_MAPS is ResNet only (got ARCH=$ARCH)" >&2; exit 1; }
[[ -z "$EXPLAIN_MAPS" || "$ARCH" == "resnet" ]] \
    || { echo "ERROR: EXPLAIN_MAPS is ResNet only (got ARCH=$ARCH)" >&2; exit 1; }
[[ -z "$EXPLAIN_RULES" || "$ARCH" == "resnet" ]] \
    || { echo "ERROR: EXPLAIN_RULES is ResNet only (got ARCH=$ARCH)" >&2; exit 1; }
[[ -z "$EXPLAIN_REFS" || "$ARCH" == "resnet" ]] \
    || { echo "ERROR: EXPLAIN_REFS is ResNet only (got ARCH=$ARCH)" >&2; exit 1; }
[[ -z "$ALPHA_MAX" || "$ARCH" == "resnet" ]] \
    || { echo "ERROR: ALPHA_MAX is ResNet only (got ARCH=$ARCH)" >&2; exit 1; }
[[ "$PREPROCESSING" == native || "$PREPROCESSING" == tv ]] \
    || { echo "ERROR: PREPROCESSING must be native or tv (got '$PREPROCESSING')" >&2; exit 1; }
[[ "$PREPROCESSING" == native || "$ARCH" == "resnet" ]] \
    || { echo "ERROR: PREPROCESSING is ResNet only (got ARCH=$ARCH)" >&2; exit 1; }
[[ -z "$CV_CLASSES" || "$CV_CLASSES" == garbage_truck || "$CV_CLASSES" == trucks ]] \
    || { echo "ERROR: CV_CLASSES must be garbage_truck or trucks (got '$CV_CLASSES')" >&2; exit 1; }
[[ -z "$CV_CLASSES" || "$ARCH" == "resnet" ]] \
    || { echo "ERROR: CV_CLASSES is ResNet only (got ARCH=$ARCH)" >&2; exit 1; }
[[ -f "$CONTAINER" ]] \
    || { echo "ERROR: container not found: $CONTAINER" >&2; exit 1; }
if [[ "$ARCH" == "resnet" ]]; then
    [[ -d /temp ]] \
        || { echo "ERROR: /temp scratch missing on $(hostname)" >&2; exit 1; }
    [[ -w /temp ]] \
        || { echo "ERROR: /temp scratch not writable on $(hostname) ($(stat -c '%U:%G %A' /temp))" >&2; exit 1; }
    [[ -d "$IMAGENET_MIRROR" ]] \
        || { echo "ERROR: ImageNet mirror missing: $IMAGENET_MIRROR" >&2; exit 1; }
fi
echo "RESOLVED: RESNET_PREPROCESSING=$PREPROCESSING python -m mthesis.run.run_pipeline ${ARGS[*]}"

apptainer run --nv \
    ${BINDS[@]+"${BINDS[@]}"} \
    --env PYTHONPATH="$REPO_ROOT" \
    --env PYTHONUNBUFFERED=1 \
    --env RESNET_PREPROCESSING="$PREPROCESSING" \
    "$CONTAINER" \
    python -m mthesis.run.run_pipeline "${ARGS[@]}"
