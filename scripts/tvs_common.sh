#!/usr/bin/env bash
# Shared setup for the train-vs-search (tvs_*) scripts. Source it; do not run it.
#   TVS_REPO        repo root (derived from this file's location)
#   TVS_RUNS        where run outputs go (default: logs/train_vs_search, git-ignored)
#   TVS_DATA        committed result data/figures (docs/train_vs_search)
#   FASTSAC_RUN     Holosoma log dir of the FastSAC run whose checkpoints/config are used
#                   (default: newest logs/hv-g1-manager/*fast_sac* with checkpoints)
#   FASTSAC_CKPT    checkpoint that provides the env config for CMA-ES runs/evals (default: newest model_*.pt in FASTSAC_RUN)
TVS_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export TVS_REPO
export TVS_RUNS=${TVS_RUNS:-$TVS_REPO/logs/train_vs_search}
export TVS_DATA=$TVS_REPO/docs/train_vs_search
# shellcheck disable=SC1091
source "$TVS_REPO/scripts/source_mujoco_setup.sh" >/dev/null 2>&1
# import holosoma (incl. holosoma.agents.cma_es) from this checkout
export PYTHONPATH=$TVS_REPO/src/holosoma${PYTHONPATH:+:$PYTHONPATH}
cd "$TVS_REPO" || exit 1
mkdir -p "$TVS_RUNS"

tvs_fastsac_run() {
  if [[ -n ${FASTSAC_RUN:-} ]]; then echo "$FASTSAC_RUN"; return; fi
  # newest FastSAC run that has checkpoints (evaluation runs also create *fast_sac* dirs, without checkpoints)
  local d
  for d in $(ls -dt "$TVS_REPO"/logs/hv-g1-manager/*fast_sac* 2>/dev/null); do
    if compgen -G "$d/model_*.pt" > /dev/null; then echo "$d"; return; fi
  done
}

tvs_config_ckpt() {
  if [[ -n ${FASTSAC_CKPT:-} ]]; then echo "$FASTSAC_CKPT"; return; fi
  ls "$(tvs_fastsac_run)"/model_*.pt 2>/dev/null | sort | tail -1
}

# Evaluation condition -> extra CLI flags.
#   train: training conditions (mixed terrain, random spawn, pushes on)
#   flat : flat plane, pushes off
tvs_condition_flags() {
  if [[ $1 == flat ]]; then
    echo "terrain:terrain-locomotion-plane --randomization.setup-terms.push-randomizer-state.params.enabled=False"
  else
    echo "--terrain.terrain-term.randomize-spawn=True --randomization.setup-terms.push-randomizer-state.params.enabled=True"
  fi
}

# Shared evaluation flags: 1,024 envs, one 20 s episode (1,000 policy steps), headless.
TVS_EVAL_FLAGS="--training.headless=True --training.num-envs=1024 --simulator.config.sim.max-episode-length-s=20.0 --training.max-eval-steps=1000"
export TVS_EVAL_FLAGS
