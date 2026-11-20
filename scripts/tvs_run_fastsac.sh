#!/usr/bin/env bash
# FastSAC baseline, G1 29-DoF velocity tracking, experiment spec: 4,096 envs, seed 1, mixed terrain scale 1.0, pushes on,
# no camera, wall-clock budget including startup.
# Only deviation from the spec: simulator:mjwarp instead of Isaac Gym Preview 4
# (Isaac Gym needs Python 3.8 / PyTorch <= 2.4, which cannot run on an RTX 5080 / sm_120).
# Usage: bash scripts/tvs_run_fastsac.sh [budget_seconds=900] [tag=main] [seed=1]
# Output: $TVS_RUNS/fastsac_seed<seed>_<tag>/ (train.log, gpu.csv, t_start, t_end); checkpoints in logs/hv-g1-manager/.
source "$(dirname -- "${BASH_SOURCE[0]}")/tvs_common.sh"
BUDGET=${1:-900}; TAG=${2:-main}; SEED=${3:-1}
OUT=$TVS_RUNS/fastsac_seed${SEED}_${TAG}; mkdir -p "$OUT"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 5 > "$OUT/gpu.csv" &
SMI=$!
date +%s.%N > "$OUT/t_start"
# The budget includes startup: timeout wraps the whole Python process (SIGINT, then SIGKILL 30 s later).
timeout -s INT -k 30 "$BUDGET" python src/holosoma/holosoma/train_agent.py \
    exp:g1-29dof-fast-sac \
    simulator:mjwarp \
    logger:disabled \
    --training.seed "$SEED" \
    --training.num-envs 4096 \
    --terrain.terrain-term.scale-factor 1.0 \
    --randomization.setup-terms.push-randomizer-state.params.enabled=True \
    --logger.video.enabled=False \
    2>&1 | tee "$OUT/train.log"
echo "EXIT=${PIPESTATUS[0]}" | tee -a "$OUT/train.log"
date +%s.%N > "$OUT/t_end"
kill $SMI
