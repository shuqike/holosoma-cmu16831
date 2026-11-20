#!/usr/bin/env bash
# One-off before timed runs: let MuJoCo Warp compile and cache its GPU kernels (~3.5 min the first time), then stop as
# soon as training iterations appear. Not a training run; the timed run then starts cold but with the kernel cache.
# Usage: bash scripts/tvs_warmup.sh
HERE=$(dirname -- "${BASH_SOURCE[0]}")
source "$HERE/tvs_common.sh"
D=$TVS_RUNS/fastsac_seed1_warmup; rm -rf "$D"
bash "$HERE/tvs_run_fastsac.sh" 3600 warmup > /dev/null 2>&1 &
for i in $(seq 720); do
  sleep 5
  L=$D/train.log
  if grep -q '^EXIT=' "$L" 2>/dev/null; then echo "process ended"; break; fi
  if tr '\r' '\n' < "$L" 2>/dev/null | grep -q -E 'it/s|s/it'; then
    echo "training started after $((i * 5)) s"; sleep 60; break
  fi
done
pkill -INT -f train_agent.py; sleep 20; pkill -9 -f train_agent.py
tr '\r' '\n' < "$D/train.log" | grep -v 'generating randomized' | tail -25
du -sh ~/.cache/warp
