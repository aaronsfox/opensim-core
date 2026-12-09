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

# Select joint: "tfj" (tibiofemoral) or "pfj" (patellofemoral)
JOINT="${JOINT:-tfj}"
SIF_IMAGE="${SIF_IMAGE:-${PWD}/opensim_jam_moco.sif}"
MODEL_FILE="${MODEL_FILE:-/work/data/scherpereel_ab05/lenhart2015_AB05_scaled.osim}"
OUT_DIR="${OUT_DIR:-/work/surrogates}"
NUM_SAMPLES="${NUM_SAMPLES:-20000}"

if [[ "${JOINT}" == "tfj" ]]; then
    CONTACT_FORCE="/forceset/tf_contact"
    BOUNDS_JSON="/work/scripts/jam_moco/configs/lenhart2015_tfj_bounds.json"
    COORDS=(knee_tx_r knee_ty_r knee_tz_r knee_add_r knee_rot_r knee_flex_r)
    SAMPLES_OUT="${OUT_DIR}/tfj_samples.npz"
    SURROGATE_OUT="${OUT_DIR}/tfj_surrogate.json"
elif [[ "${JOINT}" == "pfj" ]]; then
    CONTACT_FORCE="/forceset/pf_contact"
    BOUNDS_JSON="/work/scripts/jam_moco/configs/lenhart2015_pfj_bounds.json"
    COORDS=(pf_tx_r pf_ty_r pf_tz_r pf_flex_r pf_rot_r pf_tilt_r)
    SAMPLES_OUT="${OUT_DIR}/pfj_samples.npz"
    SURROGATE_OUT="${OUT_DIR}/pfj_surrogate.json"
else
    echo "Unknown JOINT='${JOINT}'. Expected 'tfj' or 'pfj'." >&2
    exit 1
fi

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

mkdir -p "${PWD}/surrogates"

echo "=== Stage 1 (${JOINT}): Parallel 6-DOF sampling with Smith2018ArticularContactForce ==="
apptainer exec --bind "${PWD}:/work" "${SIF_IMAGE}" \
    python3 /work/scripts/jam_moco/sample_articular_contact.py \
        --model "${MODEL_FILE}" \
        --contact-force "${CONTACT_FORCE}" \
        --coords "${COORDS[@]}" \
        --bounds-json "${BOUNDS_JSON}" \
        --num-samples "${NUM_SAMPLES}" \
        --workers "${SLURM_CPUS_PER_TASK}" \
        --output "${SAMPLES_OUT}"

echo "=== Stage 2 (${JOINT}): Train C-infinity tanh-MLP surrogate & export JSON ==="
apptainer exec --bind "${PWD}:/work" "${SIF_IMAGE}" \
    python3 /work/scripts/jam_moco/train_surrogate_contact.py \
        --datasets "${SAMPLES_OUT}" \
        --hidden-dims 48 48 \
        --epochs 1500 \
        --output "${SURROGATE_OUT}"
