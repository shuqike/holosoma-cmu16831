#!/usr/bin/env bash
# Fixed-command evaluation of FastSAC checkpoints in both conditions (train: mixed terrain + pushes; flat: no pushes).
# Usage: bash scripts/tvs_fixed_cmd_eval.sh [iterations="7000"] [conditions="train flat"]
# Output: $TVS_RUNS/fastsac_eval_fixed/model_<it>_<cond>.json   (summarise with tvs_summarize_fixed.py)
source "$(dirname -- "${BASH_SOURCE[0]}")/tvs_common.sh"
R=$(tvs_fastsac_run); E=$TVS_RUNS/fastsac_eval_fixed; mkdir -p "$E"
for it in ${1:-7000}; do
  ck=$(printf "%s/model_%07d.pt" "$R" "$it")
  for cond in ${2:-train flat}; do
    b=$(printf "model_%07d_%s" "$it" "$cond")
    # shellcheck disable=SC2046,SC2086
    python scripts/tvs_fixed_cmd_eval.py "$E/$b.json" --checkpoint="$ck" $TVS_EVAL_FLAGS \
      $(tvs_condition_flags "$cond") > "$E/$b.log" 2>&1
    echo "$b exit=$?"
  done
done
