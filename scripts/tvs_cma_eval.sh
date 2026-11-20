#!/usr/bin/env bash
# Evaluate a CMA-ES search result with exactly the FastSAC evaluation settings:
# random commands (mixed terrain + pushes) and fixed commands in both conditions.
# Usage: bash scripts/tvs_cma_eval.sh <run dir with cma_state.json> [mean|best] [conditions="train flat"]
# Output: <run dir>/eval/{random_<w>,fixed_<w>_train,fixed_<w>_flat}.json
source "$(dirname -- "${BASH_SOURCE[0]}")/tvs_common.sh"
D=${1:?run dir}; W=${2:-mean}; S=$D/cma_state.json; E=$D/eval; mkdir -p "$E"
CKPT=$(tvs_config_ckpt)
if [[ -z ${SKIP_RANDOM:-} ]]; then
  # shellcheck disable=SC2086
  python scripts/tvs_cma_eval.py random "$S" "$W" "$E/random_$W.json" --checkpoint="$CKPT" $TVS_EVAL_FLAGS \
    --terrain.terrain-term.randomize-spawn=True > "$E/random_$W.log" 2>&1
  echo "random exit=$?"
fi
for cond in ${3:-train flat}; do
  # shellcheck disable=SC2046,SC2086
  python scripts/tvs_cma_eval.py fixed "$S" "$W" "$E/fixed_${W}_$cond.json" --checkpoint="$CKPT" $TVS_EVAL_FLAGS \
    $(tvs_condition_flags "$cond") > "$E/fixed_${W}_$cond.log" 2>&1
  echo "fixed $cond exit=$?"
done
