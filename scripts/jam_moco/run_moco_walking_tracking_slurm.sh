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
# walking trial (scripts/jam_moco/moco_walking_tracking.py), in two stages:
#
#   stage 1  temporary reserves on the 11 secondary knee/patella coordinates,
#            filled by inverse dynamics, so the COMAK guess starts balanced
#            -> ${OUT}/stage1
#   stage 2  secondary reserves removed, started from stage 1's solution
#            -> ${OUT}/stage2
#
# Needs a container built from jam-comak-rebuild (per-coordinate implicit
# acceleration weights in MocoCasADiSolver).
#
#   STAGES=both  stage 1 then stage 2 (default)
#   STAGES=1     stage 1 only
#   STAGES=2     stage 2 only, from ${OUT}/stage1/tracking_solution.sto
#   MODE=check   evaluate stage 1's guess only (IPOPT iteration 0); quick.
#   MODE=diag    mesh-resolution diagnostic: stage 1 on a short stance window
#                (DIAG_START-DIAG_STOP, default 1.36-1.56 s, the first loading
#                peak) with DIAG_MESH intervals (default 40, i.e. 5 ms)
#                -> ${OUT}_diag/mesh${DIAG_MESH}. Submit DIAG_MESH=10 (the
#                20 ms spacing of the full run) alongside as the control.
#                DIAG_E scales the cartilage elastic modulus (softer contact;
#                default 1) -> ${OUT}_diag/mesh${DIAG_MESH}_E${DIAG_E}, with
#                secondary reserve bound DIAG_RESERVE_BOUND (default 400 x 10 =
#                4000 N or N*m when DIAG_E < 1, so the guess starts balanced).
#
# STAGE1_ARGS / STAGE2_ARGS / EXTRA_ARGS (both stages) add script options.
# Plots are made locally afterwards, e.g.
#   python scripts/jam_moco/plot_replica_vs_comak.py projects/moco_walking/step3_tracking_5a/stage2 \
#       --solution tracking_solution.sto --outputs tracking_outputs.sto
#
# Examples:
#   sbatch scripts/jam_moco/run_moco_walking_tracking_slurm.sh
#   sbatch --export=ALL,MODE=check --time=02:00:00 scripts/jam_moco/run_moco_walking_tracking_slurm.sh
#   sbatch --export=ALL,STAGES=2 scripts/jam_moco/run_moco_walking_tracking_slurm.sh
#   sbatch --export=ALL,MODE=diag,DIAG_MESH=40 --time=12:00:00 scripts/jam_moco/run_moco_walking_tracking_slurm.sh
#   sbatch --export=ALL,MODE=diag,DIAG_MESH=10,DIAG_E=0.1 --time=06:00:00 scripts/jam_moco/run_moco_walking_tracking_slurm.sh

set -euo pipefail
mkdir -p logs

MODE="${MODE:-solve}"
STAGES="${STAGES:-both}"
SIF_IMAGE="${SIF_IMAGE:-${PWD}/opensim_jam_comak.sif}"
SETTINGS="${SETTINGS:-/work/projects/comak_walking/results/inputs/comak_settings.xml}"
OUT="${OUT:-/work/projects/moco_walking/step3_tracking_5a}"
THREADS="${SLURM_CPUS_PER_TASK:-8}"
read -ra EXTRA <<< "${EXTRA_ARGS:-}"
read -ra S1 <<< "${STAGE1_ARGS:---max-iterations 1000}"
read -ra S2 <<< "${STAGE2_ARGS:-}"

for f in "${SETTINGS}" /work/projects/comak_walking/results/comak/walking_states.sto \
         /work/projects/comak_walking/results/comak/walking_activations.sto; do
    [[ -f "${PWD}${f#/work}" ]] || { echo "Missing ${f}: run the COMAK walking example first." >&2; exit 1; }
done

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

run_stage() {  # run_stage <out dir> <args...>
    local dir="$1"; shift
    mkdir -p "${PWD}${dir#/work}"
    # Run from the output folder so IPOPT's ipopt.opt and any CasADi files land there.
    apptainer exec --bind "${PWD}:/work" --pwd "${dir}" "${SIF_IMAGE}" \
        python3 -u /work/scripts/jam_moco/moco_walking_tracking.py \
            --settings "${SETTINGS}" --out "${dir}" --threads "${THREADS}" "$@"
}

echo "Moco walking tracking (5a): mode=${MODE} stages=${STAGES} threads=${THREADS} out=${OUT}"
if [[ "${MODE}" == "check" ]]; then
    run_stage "${OUT}_check/stage1" --secondary-reserves --check-only "${S1[@]}" "${EXTRA[@]}"
    echo "Done: ${OUT}_check/stage1"
    exit 0
fi
if [[ "${MODE}" == "diag" ]]; then
    DIAG_START="${DIAG_START:-1.36}"
    DIAG_STOP="${DIAG_STOP:-1.56}"
    DIAG_MESH="${DIAG_MESH:-40}"
    DIAG_E="${DIAG_E:-1}"
    DIR="${OUT}_diag/mesh${DIAG_MESH}"
    SOFT=()
    if [[ "${DIAG_E}" != "1" ]]; then
        DIR="${DIR}_E${DIAG_E}"
        SOFT=(--contact-modulus-scale "${DIAG_E}"
              --secondary-reserve-bound "${DIAG_RESERVE_BOUND:-400}")
    fi
    echo "=== Diagnostic: stage 1, ${DIAG_START}-${DIAG_STOP} s, ${DIAG_MESH} mesh intervals, E x${DIAG_E} ==="
    run_stage "${DIR}" --secondary-reserves --start "${DIAG_START}" --stop "${DIAG_STOP}" \
        --mesh-intervals "${DIAG_MESH}" "${SOFT[@]}" "${S1[@]}" "${EXTRA[@]}"
    echo "Done: ${DIR}"
    exit 0
fi
if [[ "${STAGES}" == "both" || "${STAGES}" == "1" ]]; then
    echo "=== Stage 1: temporary secondary reserves ==="
    run_stage "${OUT}/stage1" --secondary-reserves "${S1[@]}" "${EXTRA[@]}"
fi
if [[ "${STAGES}" == "both" || "${STAGES}" == "2" ]]; then
    GUESS="${OUT}/stage1/tracking_solution.sto"
    [[ -f "${PWD}${GUESS#/work}" ]] || { echo "Missing ${GUESS}: run stage 1 first." >&2; exit 1; }
    echo "=== Stage 2: secondary reserves removed, from stage 1 ==="
    run_stage "${OUT}/stage2" --guess "${GUESS}" "${S2[@]}" "${EXTRA[@]}"
fi
echo "Done: ${OUT}"
