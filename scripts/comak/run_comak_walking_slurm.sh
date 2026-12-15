#!/bin/bash
#SBATCH --job-name=comak_walking
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#
# COMAK reference run (OpenSim-JAM walking example) inside the Comak image.
# Run from the repository root after:
#   bash scripts/comak/fetch_jam_resources.sh
# Options (environment variables):
#   STOP_TIME=1.26      10-frame smoke test (default 2.36 = full example)
#   OUT_DIR=...         results folder (default projects/comak_walking/results)
#   EXTRA_ARGS="--skip-ik"   extra run_comak_walking.py options
#   SIF_IMAGE=...       default opensim_jam_comak.sif
set -euo pipefail
mkdir -p logs

SIF_IMAGE="${SIF_IMAGE:-${PWD}/opensim_jam_comak.sif}"
STOP_TIME="${STOP_TIME:-2.36}"
OUT_DIR="${OUT_DIR:-projects/comak_walking/results}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
read -ra EXTRA <<< "${EXTRA_ARGS}"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

echo "COMAK walking reference: stop_time=${STOP_TIME} -> ${OUT_DIR} (image ${SIF_IMAGE})"
apptainer exec --bind "${PWD}:/work" --pwd /work "${SIF_IMAGE}" \
    python3 -u scripts/comak/run_comak_walking.py \
        --jam-resources projects/comak_walking/data/jam-resources \
        --stop-time "${STOP_TIME}" \
        --output-dir "${OUT_DIR}" \
        ${EXTRA[@]+"${EXTRA[@]}"}
