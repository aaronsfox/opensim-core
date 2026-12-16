#!/bin/bash
#SBATCH --job-name=moco_walking_step1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#
# Moco walking, step 1: check the smooth (Moco) knee model against the COMAK
# walking reference, before any Moco solve. Needs the COMAK walking run
# (projects/comak_walking/results) and the walking surrogates
# (projects/moco_walking/surrogates_traj/{tfj,pfj}_surrogate.json by default, from
# run_surrogate_pipeline_slurm.sh). Outputs in projects/moco_walking/step1_smooth_vs_comak:
#   1. compare_smooth_vs_comak.py: ligament and contact forces along every COMAK
#      frame, original model vs three smooth variants: the contact surrogates,
#      and Smith2018SmoothArticularContactForce with normal and with gradient
#      force directions (comparison.json, *.sto, <variant>_model.osim).
#   2. comak_residuals.py in the original and each variant: is the COMAK
#      solution still in equilibrium when ligaments and contact are smooth?
#
# Run from the repository root:  sbatch scripts/jam_moco/run_moco_walking_step1_slurm.sh

set -euo pipefail
mkdir -p logs

SIF_IMAGE="${SIF_IMAGE:-${PWD}/opensim_jam_comak.sif}"
JAMRES=/work/projects/comak_walking/data/jam-resources
MODEL="${JAMRES}/models/knee_healthy/lenhart2015/lenhart2015.osim"
COMAK=/work/projects/comak_walking/results
# SURR: surrogates folder under /work (default: the walking-trajectory retrain)
SURR="${SURR:-/work/projects/moco_walking/surrogates_traj}"
OUT="${OUT:-/work/projects/moco_walking/step1_smooth_vs_comak}"

for f in comak/walking_states.sto comak/walking_force.sto inputs/comak_settings.xml; do
    [[ -f "${PWD}${COMAK#/work}/${f}" ]] || { echo "Missing ${COMAK}/${f}: run the COMAK walking example first." >&2; exit 1; }
done
for j in tfj pfj; do
    [[ -f "${PWD}${SURR#/work}/${j}_surrogate.json" ]] || { echo "Missing ${SURR}/${j}_surrogate.json: run run_surrogate_pipeline_slurm.sh (JOINT=${j})." >&2; exit 1; }
done
mkdir -p "${PWD}${OUT#/work}"

run() { apptainer exec --bind "${PWD}:/work" --pwd /work "${SIF_IMAGE}" "$@"; }

echo "=== 1. Ligament and contact forces: original vs smooth models along the COMAK frames ==="
run python3 -u scripts/jam_moco/compare_smooth_vs_comak.py \
    --model "${MODEL}" \
    --states "${COMAK}/comak/walking_states.sto" \
    --surrogate "tf_contact=${SURR}/tfj_surrogate.json" \
    --surrogate "pf_contact=${SURR}/pfj_surrogate.json" \
    --smooth-mesh normal --smooth-mesh gradient \
    --out "${OUT}"

echo "=== 2. COMAK equilibrium residuals in the original and each smooth model ==="
run python3 -u scripts/comak/comak_residuals.py "${COMAK}/comak" --prefix walking \
    --settings "${COMAK}/inputs/comak_settings.xml" \
    --out-dir "${OUT}" --out-suffix residuals_original
for V in surrogate smooth_mesh_normal smooth_mesh_gradient; do
    echo "--- ${V}"
    run python3 -u scripts/comak/comak_residuals.py "${COMAK}/comak" --prefix walking \
        --settings "${COMAK}/inputs/comak_settings.xml" \
        --model "${OUT}/${V}_model.osim" \
        --out-dir "${OUT}" --out-suffix "residuals_${V}"
done

echo "Done: ${OUT}"
