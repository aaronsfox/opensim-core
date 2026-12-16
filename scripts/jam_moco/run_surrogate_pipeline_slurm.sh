#!/bin/bash
#SBATCH --job-name=jam_surrogate_fit
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -euo pipefail
mkdir -p logs

# Select joint: "tfj" (tibiofemoral) or "pfj" (patellofemoral).
# A surrogate is specific to one model's cartilage meshes: set MODEL_FILE to the
# model the simulation uses and OUT_DIR to that project's surrogates folder, e.g.
# (Moco walking, the jam-resources Lenhart model used by the COMAK walking run):
#   JOINT=tfj MODEL_FILE=/work/projects/comak_walking/data/jam-resources/models/knee_healthy/lenhart2015/lenhart2015.osim \
#   BOUNDS_JSON=/work/scripts/jam_moco/configs/lenhart2015_walking_tfj_bounds.json \
#   OUT_DIR=/work/projects/moco_walking/surrogates SIF_IMAGE=$PWD/opensim_jam_comak.sif \
#   sbatch scripts/jam_moco/run_surrogate_pipeline_slurm.sh
JOINT="${JOINT:-tfj}"
SIF_IMAGE="${SIF_IMAGE:-${PWD}/opensim_jam_moco.sif}"
MODEL_FILE="${MODEL_FILE:-/work/data/scherpereel_ab05/lenhart2015_AB05_scaled.osim}"
OUT_DIR="${OUT_DIR:-/work/surrogates}"
NUM_SAMPLES="${NUM_SAMPLES:-15000}"
# Force-targeted sampling: each pose is moved along a search line so it hits a drawn
# contact force in [0, TARGET_FORCE_MAX] N (set TARGET_COORD="" for plain LHS).
#   TFJ: axis search on knee_ty_r.
#   PFJ: radial search in (pf_tx_r, pf_ty_r) about RADIAL_CENTER, the arc the patella's
#        contact-onset points lie on (fitted from the first PFJ run: radius 29.5 mm,
#        scatter 2.7 mm). Contact only occurred for pf_ty < 0, i.e. angles below ~+14 deg.
TARGET_FORCE_MAX="${TARGET_FORCE_MAX:-10000}"
# Trajectory sampling: TRAJECTORY=<.sto/.mot with the joint's coordinates> draws
# TRAJECTORY_FRACTION of the poses around its frames (Gaussian jitter, JITTER_STD
# per coordinate or the sampler's 1.5 mm / 0.05 rad default); the rest are LHS
# within the bounds. Force targeting still moves each pose along its search line.
TRAJECTORY="${TRAJECTORY:-}"
TRAJECTORY_FRACTION="${TRAJECTORY_FRACTION:-0.7}"
JITTER_STD="${JITTER_STD:-}"
# Network and training
HIDDEN_DIMS="${HIDDEN_DIMS:-48 48}"
EPOCHS="${EPOCHS:-1500}"

if [[ "${JOINT}" == "tfj" ]]; then
    CONTACT_FORCE="/forceset/tf_contact"
    BOUNDS_JSON="${BOUNDS_JSON:-/work/scripts/jam_moco/configs/lenhart2015_tfj_bounds.json}"
    COORDS=(knee_tx_r knee_ty_r knee_tz_r knee_add_r knee_rot_r knee_flex_r)
    SAMPLES_OUT="${OUT_DIR}/tfj_samples.npz"
    SURROGATE_OUT="${OUT_DIR}/tfj_surrogate.json"
    TARGET_COORD="${TARGET_COORD-knee_ty_r}"
    MAX_FORCE="${MAX_FORCE:-15000}"
elif [[ "${JOINT}" == "pfj" ]]; then
    CONTACT_FORCE="/forceset/pf_contact"
    BOUNDS_JSON="${BOUNDS_JSON:-/work/scripts/jam_moco/configs/lenhart2015_pfj_bounds.json}"
    COORDS=(pf_tx_r pf_ty_r pf_tz_r pf_flex_r pf_rot_r pf_tilt_r)
    SAMPLES_OUT="${OUT_DIR}/pfj_samples.npz"
    SURROGATE_OUT="${OUT_DIR}/pfj_surrogate.json"
    TARGET_COORD="${TARGET_COORD-pf_tx_r pf_ty_r}"
    RADIAL_CENTER="${RADIAL_CENTER:-0.0297 -0.0070}"
    RADIAL_ANGLE_RANGE="${RADIAL_ANGLE_RANGE:--105 30}"
    RADIAL_RADIUS_RANGE="${RADIAL_RADIUS_RANGE:-0.012 0.050}"
    MAX_FORCE="${MAX_FORCE:-15000}"
else
    echo "Unknown JOINT='${JOINT}'. Expected 'tfj' or 'pfj'." >&2
    exit 1
fi

TARGET_ARGS=()
if [[ -n "${TARGET_COORD}" ]]; then
    read -r -a TARGET_COORD_ARR <<< "${TARGET_COORD}"
    TARGET_ARGS=(--target-force-coord "${TARGET_COORD_ARR[@]}" --target-force-max "${TARGET_FORCE_MAX}")
    if [[ ${#TARGET_COORD_ARR[@]} -eq 2 ]]; then
        read -r -a _C <<< "${RADIAL_CENTER}"
        read -r -a _A <<< "${RADIAL_ANGLE_RANGE}"
        read -r -a _R <<< "${RADIAL_RADIUS_RANGE}"
        TARGET_ARGS+=(--radial-center "${_C[@]}" --radial-angle-range "${_A[@]}" --radial-radius-range "${_R[@]}")
    fi
fi

TRAJ_ARGS=()
if [[ -n "${TRAJECTORY}" ]]; then
    TRAJ_ARGS=(--trajectory "${TRAJECTORY}" --trajectory-fraction "${TRAJECTORY_FRACTION}")
    if [[ -n "${JITTER_STD}" ]]; then
        read -r -a _J <<< "${JITTER_STD}"
        TRAJ_ARGS+=(--jitter-std "${_J[@]}")
    fi
fi
read -r -a HIDDEN_ARR <<< "${HIDDEN_DIMS}"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

# OUT_DIR is a container path under /work (= ${PWD}); create it on the host.
mkdir -p "${PWD}${OUT_DIR#/work}"
echo "Model: ${MODEL_FILE}"
echo "Bounds: ${BOUNDS_JSON}"
echo "Trajectory: ${TRAJECTORY:-none} (fraction ${TRAJECTORY_FRACTION}); targets up to ${TARGET_FORCE_MAX} N; network ${HIDDEN_DIMS}, ${EPOCHS} epochs"
echo "Output: ${OUT_DIR} (image ${SIF_IMAGE})"

echo "=== Stage 1 (${JOINT}): Parallel 6-DOF sampling with Smith2018ArticularContactForce ==="
apptainer exec --bind "${PWD}:/work" "${SIF_IMAGE}" \
    python3 /work/scripts/jam_moco/sample_articular_contact.py \
        --model "${MODEL_FILE}" \
        --contact-force "${CONTACT_FORCE}" \
        --coords "${COORDS[@]}" \
        --bounds-json "${BOUNDS_JSON}" \
        --num-samples "${NUM_SAMPLES}" \
        --workers "${SLURM_CPUS_PER_TASK}" \
        ${TARGET_ARGS[@]+"${TARGET_ARGS[@]}"} \
        ${TRAJ_ARGS[@]+"${TRAJ_ARGS[@]}"} \
        --output "${SAMPLES_OUT}"

echo "=== Stage 2 (${JOINT}): Train C-infinity tanh-MLP surrogate & export JSON ==="
apptainer exec --bind "${PWD}:/work" "${SIF_IMAGE}" \
    python3 /work/scripts/jam_moco/train_surrogate_contact.py \
        --datasets "${SAMPLES_OUT}" \
        --hidden-dims "${HIDDEN_ARR[@]}" \
        --epochs "${EPOCHS}" \
        --max-force "${MAX_FORCE}" \
        --output "${SURROGATE_OUT}"
