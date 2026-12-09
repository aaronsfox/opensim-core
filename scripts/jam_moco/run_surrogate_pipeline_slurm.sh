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

SIF_IMAGE="/path/to/opensim_jam_moco.sif"
MODEL_FILE="/work/models/knee_6dof_jam.osim"
CONTACT_FORCE="/forceset/tf_contact"
BOUNDS_JSON="/work/models/tfj_bounds.json"
OUT_DIR="/work/surrogates"

# Example 6-DOF tibiofemoral coordinates (update to match your .osim model)
COORDS=(knee_tx knee_ty knee_tz knee_adduction knee_rotation knee_flexion)

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

mkdir -p "${PWD}/surrogates"

echo "=== Stage 1: Parallel 6-DOF sampling with Smith2018ArticularContactForce ==="
apptainer exec --bind "${PWD}:/work" "${SIF_IMAGE}" \
    python3 /work/scripts/jam_moco/sample_articular_contact.py \
        --model "${MODEL_FILE}" \
        --contact-force "${CONTACT_FORCE}" \
        --coords "${COORDS[@]}" \
        --bounds-json "${BOUNDS_JSON}" \
        --num-samples 20000 \
        --workers "${SLURM_CPUS_PER_TASK}" \
        --output "${OUT_DIR}/tfj_samples.npz"

echo "=== Stage 2: Train C-infinity tanh-MLP surrogate & export JSON ==="
apptainer exec --bind "${PWD}:/work" "${SIF_IMAGE}" \
    python3 /work/scripts/jam_moco/train_surrogate_contact.py \
        --datasets "${OUT_DIR}/tfj_samples.npz" \
        --hidden-dims 48 48 \
        --epochs 1500 \
        --output "${OUT_DIR}/tfj_surrogate.json"
