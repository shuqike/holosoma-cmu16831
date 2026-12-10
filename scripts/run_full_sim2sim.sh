#!/usr/bin/env bash
# Verifies/completes the pilot, fills missing full-study episodes, then analyzes.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/sim2sim/workflow.sh"
sim2sim_workflow full "$@"
