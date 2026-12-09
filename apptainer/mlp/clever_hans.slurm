#!/bin/bash
#SBATCH --job-name=mlp-clever-hans
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Clever Hans study for the MLPs, for zero_vs_one and loop_vs_noloop:
#   1. train one source and one target MLP on MNIST with the corner square on the
#      positive class (the layer 2 config, same seeds as run_0 of ckpts/mlp_idx2)
#      and run the transfer pipeline on them (activations, logistic and
#      diff-of-means probes, affine maps, ROC-AUC, cosine similarities, steering)
#   2. the layer 3 config copies those models (models_from), so both layers
#      are studied on the very same Clever Hans models
#   3. evaluate them against the clean models of CLEAN_MODELS_FROM, which are
#      read and never retrained: accuracy on clean, stamped and swapped test
#      sets, prediction on a blank image with and without the square, and
#      IG / GradientShap / LRP heatmaps of the predicted class
#   4. steer the square out of the Clever Hans target with a square probe fitted
#      on the Clever Hans source and on the clean source, and compare accuracy
#
#   Clever Hans models -> ckpts/mlp/<pair>/<concept>/clever_hans_idx{2,3}/run_0/
#   Pipeline results   -> the same folders
#   Behaviour, removal -> ckpts/mlp/<pair>/<concept>/clever_hans_idx2/clever_hans/
#
# Needs MNIST already fetched (see apptainer/mlp/load_MNIST.slurm) and the
# models of CLEAN_MODELS_FROM.
#
# CLEAN_MODELS_FROM  clean models' run folder, '{pair}' and '{experiment}' expand
#                    (default ckpts/mlp_idx2/{pair}/{experiment}/vary_data_fix_models)
# FORCE              set to 1 to retrain and re-evaluate over cached stages
#
# The explanation and plot stages of the pipeline are not run here:
#   PARAMS=params/mlp/clever_hans_idx2.json ADD_ARTIFACT=1 sbatch apptainer/run_pipeline.slurm
#
# Submit with:  sbatch apptainer/mlp/clever_hans.slurm
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

# Single-quoted default: the first '}' would otherwise close ${...:-...}.
DEFAULT_CLEAN_MODELS_FROM='ckpts/mlp_idx2/{pair}/{experiment}/vary_data_fix_models'
CLEAN_MODELS_FROM="${CLEAN_MODELS_FROM:-$DEFAULT_CLEAN_MODELS_FROM}"
FORCE="${FORCE:-}"

OVERWRITE=()
case "${FORCE,,}" in
    "" | 0 | false | no | off) : ;;
    1 | true | yes | on) OVERWRITE=(overwrite=true) ;;
    *) echo "ERROR: FORCE must be 0 or 1 (got '$FORCE')" >&2; exit 1 ;;
esac

# Hydra reads braces as syntax, so the template travels single-quoted.
[[ -d "${CLEAN_MODELS_FROM%%\{*}" ]] \
    || { echo "ERROR: no clean models under ${CLEAN_MODELS_FROM%%\{*}" >&2; exit 1; }

run_stage() {
    apptainer run --nv \
        --env PYTHONPATH="$REPO_ROOT" \
        --env PYTHONUNBUFFERED=1 \
        "$CONTAINER" \
        python -m "$@"
}

pipeline() {  # pipeline <params> <stage>
    run_stage mthesis.run.run_pipeline arch=mlp concept=all \
        params_path="$1" add_artifact=true only="$2" \
        ${OVERWRITE[@]+"${OVERWRITE[@]}"}
}

# idx2 first: idx3 copies its models.
for idx in 2 3; do
    echo "=== [1-2/4] train and transfer pipeline, layer ${idx} config ==="
    for stage in run_train_mlp run_generate_activation_files_mlp \
                 run_train_cavs_affinemaps_mlp run_metrics_mlp; do
        pipeline "params/mlp/clever_hans_idx${idx}.json" "$stage"
    done
done

echo "=== [3/4] behaviour, blank image and heatmaps ==="
run_stage mthesis.run.mlp.run_clever_hans_mlp \
    params_path=params/mlp/clever_hans_idx2.json experiment=all \
    "clean_models_from='${CLEAN_MODELS_FROM}'" \
    ${OVERWRITE[@]+"${OVERWRITE[@]}"}

echo "=== [4/4] steer the square out of the Clever Hans target ==="
run_stage mthesis.run.mlp.run_remove_clever_hans_mlp \
    params_path=params/mlp/clever_hans_idx2.json experiment=all \
    "clean_models_from='${CLEAN_MODELS_FROM}'" \
    ${OVERWRITE[@]+"${OVERWRITE[@]}"}
