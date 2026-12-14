#!/bin/bash
# Submit the 3-stage landing ACL study as a chain of Slurm jobs (run from the repo root):
#   1. STAGE=calibration  - Stage 1 tracking calibration, solved once
#   2. STAGE=predictive   - array over ACL_WEIGHTS (0 = Stage 2A baseline, >0 = Stage 2B),
#                           starts only after calibration succeeds
#   3. STAGE=summarize    - compares every 2B run against 2A, after the array finishes
#
# Any variable understood by run_moco_slurm.sh can be set in the environment, e.g.
#   ACTUATION=torque GROUND_CONTACT=1 CONTACT_WEIGHT=0.05 ACL_WEIGHTS="0 0.25 1 4" \
#       bash scripts/jam_moco/submit_landing_sweep.sh
# Set SKIP_CALIBRATION=1 to reuse an existing <out-dir>/calibration/ solution.

set -euo pipefail

WORKER="scripts/jam_moco/run_moco_slurm.sh"
export ACL_WEIGHTS="${ACL_WEIGHTS:-0.0 0.25 1.0 4.0}"
read -ra WEIGHTS <<< "${ACL_WEIGHTS}"
N_WEIGHTS="${#WEIGHTS[@]}"
mkdir -p logs

DEPENDENCY=()
if [[ "${SKIP_CALIBRATION:-0}" != "1" ]]; then
    CALIB_JOB=$(sbatch --parsable --job-name=landing_calib --export=ALL,STAGE=calibration "${WORKER}")
    echo "Submitted calibration job ${CALIB_JOB}"
    DEPENDENCY=(--dependency="afterok:${CALIB_JOB}")
fi

SWEEP_JOB=$(sbatch --parsable --job-name=landing_sweep ${DEPENDENCY[@]+"${DEPENDENCY[@]}"} \
    --array="0-$((N_WEIGHTS - 1))" --export=ALL,STAGE=predictive "${WORKER}")
echo "Submitted predictive array job ${SWEEP_JOB} (w_acl = ${ACL_WEIGHTS})"

# afterany: summarize whatever finished, even if one weight failed to converge.
SUMMARY_JOB=$(sbatch --parsable --job-name=landing_summary --dependency="afterany:${SWEEP_JOB}" \
    --cpus-per-task=1 --mem=4G --time=00:30:00 --export=ALL,STAGE=summarize "${WORKER}")
echo "Submitted summary job ${SUMMARY_JOB}"
