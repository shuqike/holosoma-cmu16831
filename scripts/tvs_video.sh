#!/usr/bin/env bash
# Record a FastSAC checkpoint walking (env 0) with Holosoma's MuJoCo video recorder.
# Usage: bash scripts/tvs_video.sh [MUJOCO_GL=egl]      (FASTSAC_CKPT selects the checkpoint; default newest)
# Output: $TVS_RUNS/video/
source "$(dirname -- "${BASH_SOURCE[0]}")/tvs_common.sh"
export MUJOCO_GL=${1:-egl}
V=$TVS_RUNS/video; mkdir -p "$V"
python scripts/tvs_video.py "$V/eval_video.json" \
  --checkpoint="$(tvs_config_ckpt)" \
  --training.headless=True --training.num-envs=16 \
  --simulator.config.sim.max-episode-length-s=20.0 --terrain.terrain-term.randomize-spawn=True \
  --training.max-eval-steps=1100 \
  --logger.video.enabled=True --logger.video.interval=1 --logger.video.save-dir="$V" \
  --logger.video.upload-to-wandb=False --logger.video.output-format=mp4 \
  --logger.video.width=640 --logger.video.height=360 > "$V/video_$MUJOCO_GL.log" 2>&1
echo "EXIT=$?"
