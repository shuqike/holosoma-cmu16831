#!/usr/bin/env bash
# Uses the EC2 MuJoCo environment or an existing local holosoma-plots environment.
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $(uname -s) == Darwin ]]; then root="$repo_dir/aws-results/sim2sim"; else root="$repo_dir/logs/sim2sim"; fi
python_bin=${SIM2SIM_ANALYSIS_PYTHON:-}
if [[ -z $python_bin && -f "$repo_dir/logs/sim2sim/setup/runtime_paths.json" && $(uname -s) == Linux ]]; then
  python_bin=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["mjwarp"])' "$repo_dir/logs/sim2sim/setup/runtime_paths.json")
fi
if [[ -z $python_bin ]]; then
  for candidate in "${CONDA_PREFIX:-/nonexistent}/bin/python" /opt/miniconda3/envs/holosoma-plots/bin/python "$HOME/miniconda3/envs/holosoma-plots/bin/python"; do
    if [[ -x $candidate ]]; then python_bin=$candidate; break; fi
  done
fi
if [[ -z $python_bin ]]; then echo 'Activate holosoma-plots or set SIM2SIM_ANALYSIS_PYTHON to a Python with numpy and matplotlib.' >&2; exit 2; fi
export MPLBACKEND=Agg
exec "$python_bin" "$repo_dir/scripts/run_sim2sim.py" analyze --root "$root" "$@"
