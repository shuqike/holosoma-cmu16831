#!/bin/bash
# MuJoCo Warp training, team protocol: G1 29-DoF velocity tracking, 4096 envs, full-scale mixed terrain
# (scale_factor=1.0), pushes on, no camera/video, wall-clock budget including startup (BUDGET_S, default 900).
# Code: shuqike/holosoma-cmu16831 branch mujoco-fix (b9e5389), heightfield-contact-v3 patch applied.
# Usage: SEED=1 BUDGET_S=900 bash run_mj.sh <run_name> <exp preset> [extra tyro args...]
NAME=$1; EXP=$2; shift 2
source $HOME/exp/mj/env_mj.sh
OUT=$HOME/exp/mj/runs/$NAME; mkdir -p $OUT
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 10 > $OUT/gpu.csv &
SMI=$!
date +%s.%N > $OUT/start_time.txt
timeout --signal=INT --kill-after=60 ${BUDGET_S:-900} \
  python src/holosoma/holosoma/train_agent.py \
    exp:$EXP simulator:mjwarp logger:disabled \
    --training.seed ${SEED:-1} --training.num-envs 4096 --training.headless True \
    --training.name $NAME \
    --terrain.terrain-term.scale-factor 1.0 \
    --randomization.setup-terms.push-randomizer-state.params.enabled=True \
    --logger.video.enabled=False \
    "$@" > $OUT/train.log 2>&1
echo "exit=$?" >> $OUT/train.log
date +%s.%N > $OUT/end_time.txt
kill $SMI
