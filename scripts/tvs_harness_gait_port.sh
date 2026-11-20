#!/usr/bin/env bash
# Fixed-command evaluation inside Holosoma of a gait found with the CPU MuJoCo harness (tvs_harness/train_cma.py).
# Usage: [CMA_MODE=gait] [KP_SCALE=1] bash scripts/tvs_harness_gait_port.sh [cma json] [conditions="flat train"]
#   cma json default: docs/train_vs_search/harness_cma/cma_gait_v5.json
# Output: $TVS_RUNS/harness_gait_port/<name>_<mode>_<cond>.json
source "$(dirname -- "${BASH_SOURCE[0]}")/tvs_common.sh"
J=${1:-$TVS_DATA/harness_cma/cma_gait_v5.json}; E=$TVS_RUNS/harness_gait_port; mkdir -p "$E"
CKPT=$(tvs_config_ckpt)
for cond in ${2:-flat train}; do
  b=$(basename "$J" .json)_${CMA_MODE:-gait}_$cond
  # shellcheck disable=SC2046,SC2086
  python scripts/tvs_harness_gait_port.py "$E/$b.json" "$J" --checkpoint="$CKPT" $TVS_EVAL_FLAGS \
    $(tvs_condition_flags "$cond") > "$E/$b.log" 2>&1
  echo "$b exit=$?"
done
