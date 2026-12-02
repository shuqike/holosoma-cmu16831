#!/bin/bash
# FastSAC rerun with replay buffer 512 per env. The default 1024 needs ~11.9 of 12.2 GB VRAM on the RTX 5070, and
# under WDDM the driver then silently spills to system memory, making the update ~4.5x slower (11/17 runs in queue 1).
# Old buffer-1024 FastSAC runs are archived in runs_buf1024/ and eval_buf1024/. PPO runs (unaffected) are kept.
Q=$HOME/exp/mj
mkdir -p $Q/runs_buf1024 $Q/eval_buf1024
for d in $Q/runs/fastsac_*; do [ -d "$d" ] && [ ! -f "$d/buf512" ] && mv "$d" $Q/runs_buf1024/; done
for d in $Q/eval/fastsac_*; do [ -d "$d" ] && [ ! -f "$Q/runs/$(basename $d)/buf512" ] && mv "$d" $Q/eval_buf1024/; done
FS="g1-29dof-fast-sac --algo.config.save-interval 250 --algo.config.buffer-size 512"

run() {
  local name=$1 seed=$2; shift 2
  if [ -f $Q/runs/$name/end_time.txt ]; then echo "skip $name"; return; fi
  SEED=$seed BUDGET_S=900 bash $Q/run_mj.sh $name "$@"
  touch $Q/runs/$name/buf512
  it=$(tr '\r' '\n' < $Q/runs/$name/train.log | grep -a -E '[0-9]+/50000 \[' | tail -1 | sed 's/.*| //;s/\/50000.*//')
  echo "$(date '+%F %T') trained $name: $(tail -1 $Q/runs/$name/train.log | tail -c 20) iters=$it"
  bash $Q/eval_run.sh $name | head -1
}
for s in 1 2 3 4 5; do run fastsac_s$s $s $FS; done
for s in 1 2 3; do
  run fastsac_upd4_s$s $s $FS --algo.config.num-updates 4
  run fastsac_upd16_s$s $s $FS --algo.config.num-updates 16
  run fastsac_lr1e-4_s$s $s $FS --algo.config.actor-learning-rate 1e-4 --algo.config.critic-learning-rate 1e-4
  run fastsac_lr1e-3_s$s $s $FS --algo.config.actor-learning-rate 1e-3 --algo.config.critic-learning-rate 1e-3
done
echo QUEUE2_DONE
