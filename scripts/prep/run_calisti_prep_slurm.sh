#!/bin/bash
#SBATCH --job-name=calisti_prep
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#
# Calisti landing prep (scaling, standard IK, COMAK-IK sweep + trial COMAK-IK,
# COMAKTool + inverse dynamics)
# inside the Comak image. Run from the repository root after:
#   bash scripts/comak/fetch_jam_resources.sh
# with the raw data in projects/calisti2025_landing/data/raw/<subject>/ and
# projects/calisti2025_landing/data/raw/participant_log.xlsx.
# Options (environment variables):
#   SUBJECT=sub14                       participant id (participant_log.xlsx)
#   TRIALS="s14_SLH_f_r_t1"             space-separated C3D stems
#   EXTRA_ARGS="--run-comak-sweep --run-comak-ik --run-comak"   (default: full pathway;
#                                       e.g. "--skip-scale --skip-ik --run-comak" to rerun COMAK only)
#   SIF_IMAGE=...                       default opensim_jam_comak.sif
set -euo pipefail
mkdir -p logs

SIF_IMAGE="${SIF_IMAGE:-${PWD}/opensim_jam_comak.sif}"
SUBJECT="${SUBJECT:-sub14}"
TRIALS="${TRIALS:-s14_SLH_f_r_t1}"
EXTRA_ARGS="${EXTRA_ARGS:---run-comak-sweep --run-comak-ik --run-comak}"
read -ra TRIAL_LIST <<< "${TRIALS}"
read -ra EXTRA <<< "${EXTRA_ARGS}"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

echo "Calisti prep: ${SUBJECT} trials=${TRIALS} args=${EXTRA_ARGS} (image ${SIF_IMAGE})"
apptainer exec --bind "${PWD}:/work" --pwd /work "${SIF_IMAGE}" \
    python3 -u scripts/prep/prep_calisti_landing.py \
        --subject "${SUBJECT}" \
        --trials ${TRIAL_LIST[@]+"${TRIAL_LIST[@]}"} \
        ${EXTRA[@]+"${EXTRA[@]}"}
