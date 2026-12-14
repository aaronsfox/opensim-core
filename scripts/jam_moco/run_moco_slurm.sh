#!/bin/bash
#SBATCH --job-name=moco_jam_study
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#
# Worker script. For the landing study, submit with scripts/jam_moco/submit_landing_sweep.sh,
# which runs STAGE=calibration once, then a STAGE=predictive array over ACL_WEIGHTS
# (one weight per task), then STAGE=summarize.
# For running_pfj, submit directly as an array:  sbatch --array=0-3 --export=ALL,STUDY=running_pfj ...

set -euo pipefail
mkdir -p logs

# Select study: "landing_acl" or "running_pfj"
STUDY="${STUDY:-landing_acl}"
# Landing stage: "calibration", "predictive" (array task -> one ACL weight) or "summarize"
STAGE="${STAGE:-calibration}"
# For landing_acl: "torque" (welds PFJ, faster smoke test) or "muscle" (full DGF + PFJ)
ACTUATION="${ACTUATION:-torque}"
# Set GROUND_CONTACT=1 for predictive SmoothSphereHalfSpaceForce (zero pelvis residuals) + MocoContactTrackingGoal
GROUND_CONTACT="${GROUND_CONTACT:-1}"
# Stage 1 GRF contact-tracking weight (Stage 2 uses this x --minimized-contact-scale)
CONTACT_WEIGHT="${CONTACT_WEIGHT:-5e-3}"
EXTERNAL_LOADS="${EXTERNAL_LOADS:-/work/data/scherpereel_ab05/jump_1_external_loads.xml}"
# Kinematics reference / initial guess. Use the output of settle_knee_guess.py
# (e.g. /work/data/scherpereel_ab05/jump_1_ik_settled.sto) to start from a settled knee.
STATES_REF="${STATES_REF:-/work/data/scherpereel_ab05/jump_1_ik.sto}"
SIF_IMAGE="${SIF_IMAGE:-${PWD}/opensim_jam_moco.sif}"
# Optional: directory containing licensed libcoinhsl.so for IPOPT ma57
HSL_DIR="${HSL_DIR:-}"
# Space-separated ACL weights; array task i uses the i-th weight (0 = Stage 2A baseline)
ACL_WEIGHTS="${ACL_WEIGHTS:-0.0 0.25 1.0 4.0}"
read -ra WEIGHTS <<< "${ACL_WEIGHTS}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
GOAL_WEIGHT="${WEIGHTS[$TASK_ID]}"
THREADS="${SLURM_CPUS_PER_TASK:-1}"
# Extra study_landing_acl.py options, e.g.
#   EXTRA_ARGS="--mesh-intervals 50 --dynamics-mode implicit --max-iterations 3000"
EXTRA_ARGS="${EXTRA_ARGS:-}"
read -ra EXTRA <<< "${EXTRA_ARGS}"

# Prevent BLAS/OpenMP oversubscription when MocoCasADiSolver runs parallel nodes
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

APPTAINER_ARGS=(--bind "${PWD}:/work")
if [[ -n "${HSL_DIR}" && -d "${HSL_DIR}" ]]; then
    APPTAINER_ARGS+=(--bind "${HSL_DIR}:/opt/hsl" --env "LD_LIBRARY_PATH=/opt/hsl:${LD_LIBRARY_PATH:-}")
fi

if [[ "${STUDY}" == "landing_acl" ]]; then
    OUT_TAG="${ACTUATION}"
    if [[ "${GROUND_CONTACT}" == "1" ]]; then
        OUT_TAG="${ACTUATION}_contact"
    fi
    OUT_DIR="${OUT_DIR:-/work/results/landing_acl_${OUT_TAG}}"
    echo "Running landing_acl stage=${STAGE} (actuation=${ACTUATION}, ground_contact=${GROUND_CONTACT}," \
         "contact_weight=${CONTACT_WEIGHT}) threads=${THREADS} -> ${OUT_DIR}"

    LANDING_ARGS=(--stage "${STAGE}" --output-dir "${OUT_DIR}")
    if [[ "${STAGE}" != "summarize" ]]; then
        LANDING_ARGS+=(
            --model /work/data/scherpereel_ab05/lenhart2015_AB05_scaled.osim
            --actuation "${ACTUATION}"
            --lock-upper-limb
            --surrogate tf_contact=/work/surrogates/tfj_surrogate.json
            --passive-bounds-json /work/scripts/jam_moco/configs/lenhart2015_tfj_bounds.json
            --states-ref "${STATES_REF}"
            --t0 "${T0:-23.7800}" --t1 "${T1:-24.1750}"
            --contact-tracking-weight "${CONTACT_WEIGHT}"
            --threads "${THREADS}"
        )
        if [[ "${STAGE}" == "predictive" ]]; then
            echo "Array task ${TASK_ID}: w_acl=${GOAL_WEIGHT}"
            LANDING_ARGS+=(--acl-weights "${GOAL_WEIGHT}")
        fi
        if [[ "${GROUND_CONTACT}" == "1" ]]; then
            LANDING_ARGS+=(--ground-contact)
        fi
        if [[ "${ACTUATION}" == "muscle" ]]; then
            LANDING_ARGS+=(
                --surrogate pf_contact=/work/surrogates/pfj_surrogate.json
                --passive-bounds-json /work/scripts/jam_moco/configs/lenhart2015_pfj_bounds.json
            )
        fi
        if [[ -n "${EXTERNAL_LOADS}" ]]; then
            LANDING_ARGS+=(--external-loads "${EXTERNAL_LOADS}")
        fi
        LANDING_ARGS+=(${EXTRA[@]+"${EXTRA[@]}"})
    fi
    apptainer exec "${APPTAINER_ARGS[@]}" "${SIF_IMAGE}" \
        python3 -u /work/scripts/jam_moco/studies/study_landing_acl.py "${LANDING_ARGS[@]}"
elif [[ "${STUDY}" == "running_pfj" ]]; then
    echo "Running running_pfj with ${THREADS} threads, goal weight=${GOAL_WEIGHT}"
    apptainer exec "${APPTAINER_ARGS[@]}" "${SIF_IMAGE}" \
        python3 /work/scripts/jam_moco/studies/study_running_pfj.py \
            --model /work/models/lenhart_running_scaled.osim \
            --surrogate tf_contact=/work/surrogates/tfj_surrogate.json \
            --surrogate pf_contact=/work/surrogates/pfj_surrogate.json \
            --states-ref /work/data/running_stance_ik.sto \
            --t0 0.0 --t1 0.25 \
            --target-speed 3.5 \
            --pfj-weight "${GOAL_WEIGHT}" \
            --threads "${THREADS}" \
            --output-dir "/work/results/running_pfj_w${GOAL_WEIGHT}"
else
    echo "Unknown STUDY='${STUDY}'. Expected 'landing_acl' or 'running_pfj'." >&2
    exit 1
fi
