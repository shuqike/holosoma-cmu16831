#!/usr/bin/env bash
# Evaluate the long runs at several wall-clock budgets (default 15, 30, 60 min), for every seed:
#   FastSAC: the last checkpoint written before t_start + budget
#   CMA-ES : the snapshot cma_state_<budget>s.json (the final cma_state.json for the last budget)
# Each policy gets the same three tests as before: random commands (mixed terrain + pushes) and fixed commands in the
# train and flat conditions.
# Usage: bash scripts/tvs_eval_budgets.sh [fastsac tag=60min] [cma tag=gait60] [seeds="1 2 3"] [budgets_s="900 1800 3600"]
# Output: $TVS_RUNS/budgets/<method>_seed<s>_<budget>s_{random,fixed_train,fixed_flat}.json
source "$(dirname -- "${BASH_SOURCE[0]}")/tvs_common.sh"
FT=${1:-60min}; CT=${2:-gait60}; SEEDS=${3:-1 2 3}; BUDGETS=${4:-900 1800 3600}
E=$TVS_RUNS/budgets; mkdir -p "$E"
CFG=$(tvs_config_ckpt)
last_budget=$(echo "$BUDGETS" | tr ' ' '\n' | tail -1)
RAND="--terrain.terrain-term.randomize-spawn=True"

# run_one <fastsac|cma> <name> <checkpoint or cma state> <random|train|flat>
run_one() {
  local kind=$1 name=$2 src=$3 cond=$4 out log
  if [ "$cond" = random ]; then out=$E/${name}_random.json; else out=$E/${name}_fixed_$cond.json; fi
  log=${out%.json}.log
  [ -f "$out" ] && return  # already done (re-running resumes)
  # shellcheck disable=SC2046,SC2086
  if [ "$kind" = fastsac ] && [ "$cond" = random ]; then
    python scripts/tvs_eval_metrics.py "$out" --checkpoint="$src" $TVS_EVAL_FLAGS $RAND > "$log" 2>&1
  elif [ "$kind" = fastsac ]; then
    python scripts/tvs_fixed_cmd_eval.py "$out" --checkpoint="$src" $TVS_EVAL_FLAGS $(tvs_condition_flags "$cond") > "$log" 2>&1
  elif [ "$cond" = random ]; then
    python scripts/tvs_cma_eval.py random "$src" mean "$out" --checkpoint="$CFG" $TVS_EVAL_FLAGS $RAND > "$log" 2>&1
  else
    python scripts/tvs_cma_eval.py fixed "$src" mean "$out" --checkpoint="$CFG" $TVS_EVAL_FLAGS $(tvs_condition_flags "$cond") > "$log" 2>&1
  fi
  [ -f "$out" ] || echo "FAILED $name $cond (see $log)"
}

for seed in $SEEDS; do
  FR=$TVS_RUNS/fastsac_seed${seed}_$FT
  RD=$(cat "$FR/run_dir")
  T0=$(cut -d. -f1 "$FR/t_start")
  for b in $BUDGETS; do
    ck=""
    # the final checkpoint is written while the process shuts down after the timeout: allow 60 s for the last budget
    lim=$((T0 + b)); [ "$b" = "$last_budget" ] && lim=$((lim + 60))
    for f in $(ls "$RD"/model_*.pt | sort); do
      [ "$(stat -c %Y "$f")" -le "$lim" ] && ck=$f
    done
    if [ -z "$ck" ]; then echo "fastsac seed $seed ${b}s: no checkpoint"; continue; fi
    echo "fastsac_seed${seed}_${b}s $(basename "$ck") written at $(( $(stat -c %Y "$ck") - T0 )) s" >> "$E/checkpoints.txt"
    for c in random train flat; do run_one fastsac "fastsac_seed${seed}_${b}s" "$ck" "$c"; done
    echo "fastsac seed $seed ${b}s done"
  done
  CR=$TVS_RUNS/cma_seed${seed}_$CT
  for b in $BUDGETS; do
    st=$CR/cma_state_${b}s.json
    [ "$b" = "$last_budget" ] && st=$CR/cma_state.json
    if [ ! -f "$st" ]; then echo "cma seed $seed ${b}s: no state"; continue; fi
    for c in random train flat; do run_one cma "cma_seed${seed}_${b}s" "$st" "$c"; done
    echo "cma seed $seed ${b}s done"
  done
done
