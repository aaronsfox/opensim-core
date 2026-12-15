#!/bin/bash
# Sparse checkout of opensim-jam-org/jam-resources (Apache-2.0): the Lenhart
# 2015 knee model, its reserve actuators and the overground_17 walking trial
# used by the COMAK reference test (testComakWalking / run_comak_walking.py).
#
# Usage (from the repository root):
#   bash scripts/comak/fetch_jam_resources.sh [DEST]
# DEST defaults to projects/comak_walking/data/jam-resources (projects/ is git-ignored). Pinned to a commit so
# the reference results stay comparable.
set -euo pipefail

DEST="${1:-projects/comak_walking/data/jam-resources}"
REPO="https://github.com/opensim-jam-org/jam-resources.git"
COMMIT="73306a0f8dce2e31fea2095a27dd449bcd14d9b7"

if [[ ! -d "${DEST}/.git" ]]; then
    git clone --filter=blob:none --no-checkout "${REPO}" "${DEST}"
fi
git -C "${DEST}" sparse-checkout init --cone
git -C "${DEST}" sparse-checkout set \
    models/knee_healthy/lenhart2015 \
    models/knee_healthy/experimental_data/motion_analysis \
    matlab/example/Walking/Walking
git -C "${DEST}" checkout --quiet "${COMMIT}"
echo "jam-resources @ ${COMMIT} -> ${DEST}"
ls "${DEST}/models/knee_healthy/experimental_data/motion_analysis"
