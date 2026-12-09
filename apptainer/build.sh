#!/bin/bash
# Build the thesis apptainer image.
#
# apptainer is not installed on the Hydra main head, so first grab a CPU head
# with enough memory for mksquashfs (exit status 137 means it was OOM-killed):
#   srun --partition=cpu-2h --mem=32G --pty bash
# then run this script:
#   ./apptainer/build.sh
#
# Building takes a while; the final "Creating SIF file..." step can exceed 10 min.
set -euo pipefail

cd "$(dirname "$0")"   # build from apptainer/ so $PWD/../pyproject.toml resolves

# Bound mksquashfs memory; the image holds several GB of CUDA wheels.
apptainer build --mksquashfs-args "-processors 4 -mem 4G" \
    thesis_container.sif thesis_container.def

echo "Done. Image written to $(pwd)/thesis_container.sif"
