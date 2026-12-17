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
# Condensed replica by default: left leg, lumbar, neck and arms welded (24
# coordinates), reserves cost (tau/10 N)^2, 60 mesh intervals. --no-weld keeps
# the full skeleton; --reserve-optimal-force 1 --reserve-weight comak restores
# COMAK's 1000*tau^2; --mesh-intervals 0 uses one interval per COMAK frame.
#
# Results go to ${OUT} (default projects/moco_walking/step2_replica_condensed, or
# step2_replica_condensed_check for MODE=check). Plots are made locally afterwards:
#   python scripts/jam_moco/plot_replica_vs_comak.py projects/moco_walking/step2_replica_condensed
#
# Examples:
#   sbatch scripts/jam_moco/run_moco_walking_replica_slurm.sh
#   sbatch --export=ALL,MODE=check --time=02:00:00 scripts/jam_moco/run_moco_walking_replica_slurm.sh
#   # second stage at COMAK's reserve penalty and mesh, from the first solution:
#   sbatch --export=ALL,OUT=/work/projects/moco_walking/step2_replica_comak_weights,EXTRA_ARGS="--guess /work/projects/moco_walking/step2_replica_condensed/replica_solution.sto --reserve-optimal-force 1 --reserve-weight comak --mesh-intervals 0" \
#       scripts/jam_moco/run_moco_walking_replica_slurm.sh

set -euo pipefail
mkdir -p logs

MODE="${MODE:-solve}"
SIF_IMAGE="${SIF_IMAGE:-${PWD}/opensim_jam_comak.sif}"
SETTINGS="${SETTINGS:-/work/projects/comak_walking/results/inputs/comak_settings.xml}"
if [[ "${MODE}" == "check" ]]; then
    OUT="${OUT:-/work/projects/moco_walking/step2_replica_condensed_check}"
    MODE_ARGS=(--check-only)
else
    OUT="${OUT:-/work/projects/moco_walking/step2_replica_condensed}"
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
