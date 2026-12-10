#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/sim2sim/workflow.sh"
sim2sim_workflow pilot "$@"
