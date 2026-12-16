#!/bin/bash
#SBATCH --job-name=moco_walking_replica
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#
# Moco walking step 2: Moco replica of the COMAK walking solve
# (scripts/jam_moco/moco_comak_replica.py), started from the COMAK solution.
#
#   MODE=check  inertia check + the COMAK solution evaluated as the Moco guess
#               (IPOPT iteration 0); quick, run it first.
#   MODE=solve  full solve (default).
#
# Results go to ${OUT} (default projects/moco_walking/step2_replica, or
# step2_replica_check for MODE=check). Plots are made locally afterwards:
#   python scripts/jam_moco/plot_replica_vs_comak.py projects/moco_walking/step2_replica
#
# Examples:
#   sbatch --export=ALL,MODE=check --time=02:00:00 scripts/jam_moco/run_moco_walking_replica_slurm.sh
#   sbatch scripts/jam_moco/run_moco_walking_replica_slurm.sh
#   sbatch --export=ALL,EXTRA_ARGS="--secondary-accel-weight 0" scripts/jam_moco/run_moco_walking_replica_slurm.sh
#
# Two-stage solve (low reserve weight first, then COMAK's 1000 from that result):
#   sbatch --export=ALL,OUT=/work/projects/moco_walking/step2_replica_stageA,EXTRA_ARGS="--reserve-weight 1" \
#       scripts/jam_moco/run_moco_walking_replica_slurm.sh
#   sbatch --export=ALL,EXTRA_ARGS="--guess /work/projects/moco_walking/step2_replica_stageA/replica_solution.sto" \
#       scripts/jam_moco/run_moco_walking_replica_slurm.sh
# Every 10 iterations the current iterate is written to the output folder
# (MocoCasADiSolver trajectories), so a job that times out can be restarted with --guess.

set -euo pipefail
mkdir -p logs

MODE="${MODE:-solve}"
SIF_IMAGE="${SIF_IMAGE:-${PWD}/opensim_jam_comak.sif}"
SETTINGS="${SETTINGS:-/work/projects/comak_walking/results/inputs/comak_settings.xml}"
if [[ "${MODE}" == "check" ]]; then
    OUT="${OUT:-/work/projects/moco_walking/step2_replica_check}"
    MODE_ARGS=(--check-only)
else
    OUT="${OUT:-/work/projects/moco_walking/step2_replica}"
    MODE_ARGS=()
fi
THREADS="${SLURM_CPUS_PER_TASK:-8}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
read -ra EXTRA <<< "${EXTRA_ARGS}"

for f in "${SETTINGS}" /work/projects/comak_walking/results/comak/walking_states.sto \
         /work/projects/comak_walking/results/comak/walking_activations.sto; do
    [[ -f "${PWD}${f#/work}" ]] || { echo "Missing ${f}: run the COMAK walking example first." >&2; exit 1; }
done
mkdir -p "${PWD}${OUT#/work}"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

echo "Moco COMAK replica: mode=${MODE} threads=${THREADS} out=${OUT} extra='${EXTRA_ARGS}'"
# Run from the output folder so IPOPT's ipopt.opt and any CasADi files land there.
apptainer exec --bind "${PWD}:/work" --pwd "${OUT}" "${SIF_IMAGE}" \
    python3 -u /work/scripts/jam_moco/moco_comak_replica.py \
        --settings "${SETTINGS}" --out "${OUT}" --threads "${THREADS}" \
        "${MODE_ARGS[@]}" "${EXTRA[@]}"
echo "Done: ${OUT}"
