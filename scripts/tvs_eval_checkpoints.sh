#!/usr/bin/env bash
# Random-command evaluation (1,024 envs x one 20 s episode, mixed terrain + pushes) of every FastSAC checkpoint.
# Usage: bash scripts/tvs_eval_checkpoints.sh      (FASTSAC_RUN selects the run; default newest)
# Output: $TVS_RUNS/fastsac_eval/model_*.json
source "$(dirname -- "${BASH_SOURCE[0]}")/tvs_common.sh"
R=$(tvs_fastsac_run); E=$TVS_RUNS/fastsac_eval; mkdir -p "$E"
for ck in "$R"/model_*.pt; do
  b=$(basename "$ck" .pt)
  # shellcheck disable=SC2086
  python scripts/tvs_eval_metrics.py "$E/$b.json" --checkpoint="$ck" $TVS_EVAL_FLAGS \
    --terrain.terrain-term.randomize-spawn=True --training.export_onnx=True > "$E/$b.log" 2>&1
  echo "$b exit=$?"
done
