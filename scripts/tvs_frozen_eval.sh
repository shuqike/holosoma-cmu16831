#!/usr/bin/env bash
# Frozen first-episode evaluation (evaluate_g1_checkpoint.py protocol, see tvs_frozen_eval.py) of every FastSAC checkpoint of a run and of
# CMA-ES search results, on MuJoCo Warp. No retraining.
# Usage: bash scripts/tvs_frozen_eval.sh [cma_state.json ...]
#   FASTSAC_RUN selects the FastSAC run (default: newest with checkpoints); FROZEN_CKPTS="model_0007000 ..." limits it.
#   Each CMA-ES state is evaluated with the run's newest checkpoint as task config.
# Output: $TVS_RUNS/frozen/<name>/{evaluation.json,episodes.pt,eval.log}   (summarise with tvs_summarize_frozen.py)
source "$(dirname -- "${BASH_SOURCE[0]}")/tvs_common.sh"
R=$(tvs_fastsac_run); E=$TVS_RUNS/frozen; mkdir -p "$E"
FLAGS="--training.headless=True --training.num-envs=512 --training.seed=31415 \
--simulator.config.sim.max-episode-length-s=20.0 --terrain.terrain-term.randomize-spawn=True"

run() {  # <name> <extra args...>
  local name=$1; shift
  if [ -f "$E/$name/evaluation.json" ]; then echo "$name: already done"; return; fi
  rm -rf "${E:?}/$name"; mkdir -p "$E/logs"
  # shellcheck disable=SC2086
  python scripts/tvs_frozen_eval.py "$E/$name" "$@" $FLAGS > "$E/logs/$name.log" 2>&1
  echo "$name exit=$? $(grep -o 'FROZEN_EVAL.*' "$E/logs/$name.log" | cut -c13-)"
}

for ck in "$R"/model_*.pt; do
  b=$(basename "$ck" .pt)
  if [ -n "${FROZEN_CKPTS:-}" ] && [[ " $FROZEN_CKPTS " != *" $b "* ]]; then continue; fi
  run "fastsac_$b" --checkpoint="$ck"
done
CFG=$(ls "$R"/model_*.pt | sort | tail -1)
for st in "$@"; do
  d=$(basename "$(dirname "$st")"); name=cma_${d#cma_}
  run "$name" --cma-state="$st" --checkpoint="$CFG"
done
