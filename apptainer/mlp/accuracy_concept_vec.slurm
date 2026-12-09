#!/bin/bash
#SBATCH --job-name=mlp-accuracy-concept-vec
#SBATCH --exclude=head023
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Accuracy of the concept vectors (logistic and diff-of-means probes, own and
# transferred through every affine map) as pos-vs-neg classifiers on the
# clean, stamped and swapped MNIST test sets, for zero_vs_one and
# loop_vs_noloop, at layer 2 and layer 3. Scores the Clever Hans models and the
# clean ones side by side; nothing is retrained.
#
#   Results -> ckpts/mlp/<pair>/<concept>/clever_hans_idx{2,3}/clever_hans/concept_accuracy.csv
#
# Needs MNIST already fetched (see apptainer/mlp/load_MNIST.slurm), the
# transfer pipeline of the Clever Hans configs (see apptainer/mlp/clever_hans.slurm)
# and that of the clean configs below.
#
# CLEAN_IDX2  clean layer 2 run folder, '{pair}' and '{experiment}' expand
#             (default ckpts/mlp_idx2/{pair}/{experiment}/vary_data_fix_models)
# CLEAN_IDX3  clean layer 3 run folder
#             (default ckpts/mlp_idx3/{pair}/{experiment}/vary_data_fix_models_idx3)
# FORCE       set to 1 to re-evaluate over a cached result
#
# Submit with:  sbatch apptainer/mlp/accuracy_concept_vec.slurm
set -euo pipefail

# Repo root = directory containing mthesis/, params/, ckpts/, data/
REPO_ROOT="/home/amela16/mthesis"
cd "$REPO_ROOT"
echo "REPO_ROOT=${REPO_ROOT}"
mkdir -p logs

# Thesis container, built with apptainer/build.sh.
CONTAINER="/home/amela16/mthesis/apptainer/thesis_container.sif"

# Single-quoted defaults: the first '}' would otherwise close ${...:-...}.
DEFAULT_CLEAN_IDX2='ckpts/mlp_idx2/{pair}/{experiment}/vary_data_fix_models'
DEFAULT_CLEAN_IDX3='ckpts/mlp_idx3/{pair}/{experiment}/vary_data_fix_models_idx3'
declare -A CLEAN=(
    [2]="${CLEAN_IDX2:-$DEFAULT_CLEAN_IDX2}"
    [3]="${CLEAN_IDX3:-$DEFAULT_CLEAN_IDX3}"
)
FORCE="${FORCE:-}"

OVERWRITE=()
case "${FORCE,,}" in
    "" | 0 | false | no | off) : ;;
    1 | true | yes | on) OVERWRITE=(overwrite=true) ;;
    *) echo "ERROR: FORCE must be 0 or 1 (got '$FORCE')" >&2; exit 1 ;;
esac

for idx in 2 3; do
    clean="${CLEAN[$idx]}"
    # Hydra reads braces as syntax, so the template travels single-quoted.
    [[ -d "${clean%%\{*}" ]] \
        || { echo "ERROR: no clean models under ${clean%%\{*}" >&2; exit 1; }

    echo "=== concept-vector accuracy, layer ${idx} config ==="
    apptainer run --nv \
        --env PYTHONPATH="$REPO_ROOT" \
        --env PYTHONUNBUFFERED=1 \
        "$CONTAINER" \
        python -m mthesis.run.mlp.run_concept_vector_accuracy_mlp \
        params_path="params/mlp/clever_hans_idx${idx}.json" experiment=all \
        "clean_models_from='${clean}'" \
        ${OVERWRITE[@]+"${OVERWRITE[@]}"}
done
