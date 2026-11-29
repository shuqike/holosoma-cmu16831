#!/bin/bash
# Run in the project directory under a single Slurm-allocated GPU.
set -euo pipefail
export PATH="$PWD/gpuenv/bin:$PATH" PYTHONPATH="$PWD/src/holosoma"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WANDB_MODE=disabled MPLBACKEND=Agg MUJOCO_GL=egl
export TORCHINDUCTOR_CACHE_DIR="$PWD/logs/nick_overnight/inductor-l40s"
export TRITON_CACHE_DIR="$PWD/logs/nick_overnight/triton-l40s"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
seed=${SLURM_ARRAY_TASK_ID:-1}
dir="$PWD/logs/nick_overnight/gpu/${SLURM_JOB_ID}_$seed"
mkdir -p "$dir"
train=(python src/holosoma/holosoma/train_agent.py exp:g1-29dof-fast-sac simulator:mjwarp logger:disabled
       --logger.base-dir "$dir/train" --training.seed "$seed" --training.num-envs 4096
       --terrain.terrain-term.scale-factor 1.0 --randomization.setup-terms.push-randomizer-state.params.enabled=True
       --logger.video.enabled=False --algo.config.save-interval 250)
if [[ ${1:-} == smoke ]]; then
    "${train[@]}" --algo.config.num-learning-iterations 16
    exit
fi
date +%s.%N > "$dir/start"
status=0
timeout -k 25s 900s "${train[@]}" > "$dir/fastsac.log" 2>&1 || status=$?
[[ $status == 124 || $status == 137 ]]
ck=$(python - "$dir" <<'PY'
from pathlib import Path
import sys,json
d=Path(sys.argv[1]); start=float((d/'start').read_text())
files=sorted(p for p in (d/'train').rglob('model_*.pt') if 0 < p.stat().st_mtime-start <=900 and int(p.stem.split('_')[1])>0)
p=files[-1]
(d/'endpoint.json').write_text(json.dumps(dict(checkpoint=p.name,seconds=p.stat().st_mtime-start,seed=int(d.name.split('_')[-1]))))
print(p)
PY
)
# A loaded FastSAC checkpoint can restore a trained curriculum. Use a frozen copy
# with a fresh environment for both evaluation arms and the CMA training start.
python - "$ck" "$dir" <<'PYCODE'
from pathlib import Path
import shutil,sys,torch
src=Path(sys.argv[1])
dst=Path(sys.argv[2])/"frozen"
dst.mkdir()
state=torch.load(src,map_location="cpu",weights_only=False)
state.pop("env_state",None)
torch.save(state,dst/src.name)
shutil.copy2(src.parent/"holosoma_config.yaml",dst/"holosoma_config.yaml")
PYCODE
ck="$dir/frozen/$(basename "$ck")"
export CMA_POLICY=gait CMA_ENVS_PER_CAND=64
base=(--checkpoint="$ck" --training.headless=True --simulator.config.sim.max-episode-length-s=20.0)
status=0
timeout -k 25s 900s python scripts/tvs_cma_search.py "$dir/cma" "${base[@]}" --training.num-envs=4096 --training.seed="$seed" \
  --terrain.terrain-term.randomize-spawn=True --terrain.terrain-term.scale-factor=1.0 \
  --randomization.setup-terms.push-randomizer-state.params.enabled=True > "$dir/cma.log" 2>&1 || status=$?
[[ $status == 124 || $status == 137 ]]
test -s "$dir/cma/cma_state.json"
for condition in flat mixed; do
    flags=(--terrain.terrain-term.randomize-spawn=True --randomization.setup-terms.push-randomizer-state.params.enabled=True)
    if [[ $condition == flat ]]; then flags=(terrain:terrain-locomotion-plane --randomization.setup-terms.push-randomizer-state.params.enabled=False); fi
    common=("${base[@]}" --training.num-envs=1024 --training.seed=31415 --training.max-eval-steps=1000 "${flags[@]}")
    python scripts/tvs_fixed_cmd_eval.py "$dir/fastsac_$condition.json" "${common[@]}" > "$dir/eval_fast_$condition.log" 2>&1
    python scripts/tvs_cma_eval.py fixed "$dir/cma/cma_state.json" mean "$dir/cma_$condition.json" "${common[@]}" > "$dir/eval_cma_$condition.log" 2>&1
done
