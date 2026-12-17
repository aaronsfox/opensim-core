#!/bin/bash
#SBATCH --job-name=moco_walking_tracking
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#
# Moco walking step 3 (plan phase 5a): relaxed-dynamics tracking of the COMAK
# walking trial (scripts/jam_moco/moco_walking_tracking.py), started from the
# COMAK solution. Needs a container built from jam-comak-rebuild with the
# per-coordinate implicit acceleration weights in MocoCasADiSolver.
#
#   MODE=check  evaluate the guess only (IPOPT iteration 0); quick.
#   MODE=solve  full solve (default).
#
# Results go to ${OUT} (default projects/moco_walking/step3_tracking_5a, or
# step3_tracking_5a_check). Plots are made locally afterwards:
#   python scripts/jam_moco/plot_replica_vs_comak.py projects/moco_walking/step3_tracking_5a \
#       --solution tracking_solution.sto --outputs tracking_outputs.sto
#
# Examples:
#   sbatch scripts/jam_moco/run_moco_walking_tracking_slurm.sh
#   sbatch --export=ALL,MODE=check --time=02:00:00 scripts/jam_moco/run_moco_walking_tracking_slurm.sh
#   # a firmer secondary-acceleration penalty, to its own folder:
#   sbatch --export=ALL,OUT=/work/projects/moco_walking/step3_tracking_5a_acc1e-4,EXTRA_ARGS="--secondary-accel-weight 1e-4" \
#       scripts/jam_moco/run_moco_walking_tracking_slurm.sh

set -euo pipefail
mkdir -p logs

MODE="${MODE:-solve}"
SIF_IMAGE="${SIF_IMAGE:-${PWD}/opensim_jam_comak.sif}"
SETTINGS="${SETTINGS:-/work/projects/comak_walking/results/inputs/comak_settings.xml}"
if [[ "${MODE}" == "check" ]]; then
    OUT="${OUT:-/work/projects/moco_walking/step3_tracking_5a_check}"
    MODE_ARGS=(--check-only)
else
    OUT="${OUT:-/work/projects/moco_walking/step3_tracking_5a}"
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

echo "Moco walking tracking (5a): mode=${MODE} threads=${THREADS} out=${OUT} extra='${EXTRA_ARGS}'"
# Run from the output folder so IPOPT's ipopt.opt and any CasADi files land there.
apptainer exec --bind "${PWD}:/work" --pwd "${OUT}" "${SIF_IMAGE}" \
    python3 -u /work/scripts/jam_moco/moco_walking_tracking.py \
        --settings "${SETTINGS}" --out "${OUT}" --threads "${THREADS}" \
        "${MODE_ARGS[@]}" "${EXTRA[@]}"
echo "Done: ${OUT}"
