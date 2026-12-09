#!/bin/bash
#SBATCH --job-name=build_opensim_jam_moco
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00

set -euo pipefail
mkdir -p logs

# Keep Apptainer temp/cache on workspace/scratch so compute-node /tmp doesn't fill up
export APPTAINER_TMPDIR="${PWD}/.apptainer_tmp"
export APPTAINER_CACHEDIR="${PWD}/.apptainer_cache"
mkdir -p "${APPTAINER_TMPDIR}" "${APPTAINER_CACHEDIR}"

DEF_FILE="${PWD}/scripts/jam_moco/opensim_jam_moco.def"
SIF_OUT="${PWD}/opensim_jam_moco.sif"

echo "Building ${SIF_OUT} from ${DEF_FILE} on $(hostname) with ${SLURM_CPUS_PER_TASK} CPUs..."
apptainer build "${SIF_OUT}" "${DEF_FILE}"

echo "Running container %test verification..."
apptainer test "${SIF_OUT}"

echo "Cleaning up temporary Apptainer build directory..."
rm -rf "${APPTAINER_TMPDIR}"
echo "Done: ${SIF_OUT}"
