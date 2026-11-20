#!/usr/bin/env bash
# CMA-ES search arm: same env as FastSAC (the FastSAC run's saved config), 4,096 envs, seed 1, mixed terrain,
# pushes on, wall-clock budget including startup.
# Usage: [CMA_POLICY=linear|gait] [CMA_ENVS_PER_CAND=16] bash scripts/tvs_cma_search.sh [budget_seconds=900] [tag] [seed=1]
#   (the reported gait run used CMA_POLICY=gait CMA_ENVS_PER_CAND=64)
# Output: $TVS_RUNS/cma_seed<seed>_<tag>/ (cma_state.json, cma_log.json, train.log, gpu.csv, t_start, t_end)
source "$(dirname -- "${BASH_SOURCE[0]}")/tvs_common.sh"
BUDGET=${1:-900}; TAG=${2:-${CMA_POLICY:-linear}}; SEED=${3:-1}
OUT=$TVS_RUNS/cma_seed${SEED}_${TAG}; mkdir -p "$OUT"
CKPT=$(tvs_config_ckpt)
[[ -f $CKPT ]] || { echo "no FastSAC checkpoint found: set FASTSAC_RUN or FASTSAC_CKPT"; exit 1; }
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 5 > "$OUT/gpu.csv" &
SMI=$!
date +%s.%N > "$OUT/t_start"
timeout -s INT -k 30 "$BUDGET" python scripts/tvs_cma_search.py "$OUT" \
    --checkpoint="$CKPT" \
    --training.headless=True \
    --training.num-envs=4096 \
    --training.seed="$SEED" \
    --simulator.config.sim.max-episode-length-s=20.0 \
    --terrain.terrain-term.randomize-spawn=True \
    --terrain.terrain-term.scale-factor=1.0 \
    --randomization.setup-terms.push-randomizer-state.params.enabled=True \
    2>&1 | tee "$OUT/train.log"
echo "EXIT=${PIPESTATUS[0]}" | tee -a "$OUT/train.log"
date +%s.%N > "$OUT/t_end"
kill $SMI
