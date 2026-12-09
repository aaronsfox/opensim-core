#!/bin/bash
#SBATCH --job-name=moco_jam_opt
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-4

set -euo pipefail
mkdir -p logs

SIF_IMAGE="/path/to/opensim_jam_moco.sif"
# Optional: bind directory containing licensed libcoinhsl.so for IPOPT ma57
HSL_DIR="/path/to/hsl"

# Prevent BLAS/OpenMP oversubscription when MocoCasADiSolver runs parallel nodes
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

WEIGHTS=(0.0 0.1 0.5 1.0 5.0)
GOAL_WEIGHT="${WEIGHTS[$SLURM_ARRAY_TASK_ID]}"

echo "Running Moco study with ${SLURM_CPUS_PER_TASK} threads, goal weight=${GOAL_WEIGHT}"

apptainer exec \
    --bind "${PWD}:/work" \
    --bind "${HSL_DIR}:/opt/hsl" \
    --env LD_LIBRARY_PATH="/opt/hsl:${LD_LIBRARY_PATH:-}" \
    "${SIF_IMAGE}" \
    python3 /work/run_study.py \
        --threads "${SLURM_CPUS_PER_TASK}" \
        --goal-weight "${GOAL_WEIGHT}"
