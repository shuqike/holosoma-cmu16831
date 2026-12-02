#!/bin/bash
# Full MuJoCo Warp queue: main comparison (5 seeds) then FastSAC hyperparameter sweep (3 seeds).
# Each run is frozen-evaluated right after training (never concurrently with training).
# Skips runs that already finished (end_time.txt present), so the queue can be restarted.
Q=$HOME/exp/mj
FS="g1-29dof-fast-sac --algo.config.save-interval 250"
PPO="g1-29dof --algo.config.save-interval 40"

run() {  # run <name> <seed> <preset + args...>
  local name=$1 seed=$2; shift 2
  if [ -f $Q/runs/$name/end_time.txt ]; then echo "skip $name"; return; fi
  SEED=$seed BUDGET_S=900 bash $Q/run_mj.sh $name "$@"
  echo "$(date '+%F %T') trained $name: $(tail -1 $Q/runs/$name/train.log)"
  bash $Q/eval_run.sh $name | head -1
}

for s in 1 2 3 4 5; do
  run fastsac_s$s $s $FS
  run ppo_s$s $s $PPO
done
for s in 1 2 3; do
  run fastsac_upd4_s$s $s $FS --algo.config.num-updates 4
  run fastsac_upd16_s$s $s $FS --algo.config.num-updates 16
  run fastsac_lr1e-4_s$s $s $FS --algo.config.actor-learning-rate 1e-4 --algo.config.critic-learning-rate 1e-4
  run fastsac_lr1e-3_s$s $s $FS --algo.config.actor-learning-rate 1e-3 --algo.config.critic-learning-rate 1e-3
done
echo QUEUE_DONE
