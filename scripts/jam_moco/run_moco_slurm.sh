#!/bin/bash
#SBATCH --job-name=moco_jam_study
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-3

set -euo pipefail
mkdir -p logs

# Select study: "landing_acl" or "running_pfj"
STUDY="${STUDY:-landing_acl}"
# For landing_acl: "torque" (locks PFJ, faster smoke test) or "muscle" (full DGF + PFJ)
ACTUATION="${ACTUATION:-torque}"
EXTERNAL_LOADS="${EXTERNAL_LOADS:-/work/data/scherpereel_ab05/jump_1_external_loads.xml}"
SIF_IMAGE="${SIF_IMAGE:-${PWD}/opensim_jam_moco.sif}"
# Optional: directory containing licensed libcoinhsl.so for IPOPT ma57
HSL_DIR="${HSL_DIR:-}"

# Prevent BLAS/OpenMP oversubscription when MocoCasADiSolver runs parallel nodes
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

WEIGHTS=(0.0 0.25 1.0 4.0)
GOAL_WEIGHT="${WEIGHTS[$SLURM_ARRAY_TASK_ID]}"

APPTAINER_ARGS=(--bind "${PWD}:/work")
if [[ -n "${HSL_DIR}" && -d "${HSL_DIR}" ]]; then
    APPTAINER_ARGS+=(--bind "${HSL_DIR}:/opt/hsl" --env "LD_LIBRARY_PATH=/opt/hsl:${LD_LIBRARY_PATH:-}")
fi

echo "Running ${STUDY} (actuation=${ACTUATION}) with ${SLURM_CPUS_PER_TASK} threads, goal weight=${GOAL_WEIGHT}"

if [[ "${STUDY}" == "landing_acl" ]]; then
    LANDING_ARGS=(
        --model /work/data/scherpereel_ab05/lenhart2015_AB05_scaled.osim
        --actuation "${ACTUATION}"
        --lock-upper-limb
        --surrogate tf_contact=/work/surrogates/tfj_surrogate.json
        --states-ref /work/data/scherpereel_ab05/jump_1_ik.sto
        --t0 "${T0:-0.0}" --t1 "${T1:-0.35}"
        --acl-weight "${GOAL_WEIGHT}"
        --threads "${SLURM_CPUS_PER_TASK}"
        --output-dir "/work/results/landing_acl_${ACTUATION}_w${GOAL_WEIGHT}"
    )
    if [[ "${ACTUATION}" == "muscle" ]]; then
        LANDING_ARGS+=(--surrogate pf_contact=/work/surrogates/pfj_surrogate.json)
    fi
    if [[ -n "${EXTERNAL_LOADS}" ]]; then
        LANDING_ARGS+=(--external-loads "${EXTERNAL_LOADS}")
    fi
    apptainer exec "${APPTAINER_ARGS[@]}" "${SIF_IMAGE}" \
        python3 -u /work/scripts/jam_moco/studies/study_landing_acl.py "${LANDING_ARGS[@]}"
elif [[ "${STUDY}" == "running_pfj" ]]; then
    apptainer exec "${APPTAINER_ARGS[@]}" "${SIF_IMAGE}" \
        python3 /work/scripts/jam_moco/studies/study_running_pfj.py \
            --model /work/models/lenhart_running_scaled.osim \
            --surrogate tf_contact=/work/surrogates/tfj_surrogate.json \
            --surrogate pf_contact=/work/surrogates/pfj_surrogate.json \
            --states-ref /work/data/running_stance_ik.sto \
            --t0 0.0 --t1 0.25 \
            --target-speed 3.5 \
            --pfj-weight "${GOAL_WEIGHT}" \
            --threads "${SLURM_CPUS_PER_TASK}" \
            --output-dir "/work/results/running_pfj_w${GOAL_WEIGHT}"
else
    echo "Unknown STUDY='${STUDY}'. Expected 'landing_acl' or 'running_pfj'." >&2
    exit 1
fi
