#!/usr/bin/env bash
# Idempotent EC2 setup: separate runtimes, preflight, tests, and provenance.
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
repair=false
if [[ ${1:-} == --repair ]]; then repair=true; shift; fi
if [[ $# -gt 0 ]]; then echo 'Usage: bash scripts/setup_sim2sim.sh [--repair]' >&2; exit 2; fi
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then echo 'Setup requires Linux x86_64; run on EC2.' >&2; exit 2; fi
setup_dir="$repo_dir/logs/sim2sim/setup/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$setup_dir"
exec > >(tee -a "$setup_dir/console.log") 2>&1
python3 - "$setup_dir/run.json" <<'PYINIT'
import json,sys,time
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({"status":"running","started_unix_s":time.time()},indent=2)+"\n")
PYINIT
setup_exit() {
  local code=$?
  python3 - "$setup_dir/run.json" "$code" <<'PYEXIT'
import json,sys,time
from pathlib import Path
path=Path(sys.argv[1]); state=json.loads(path.read_text())
state.update(status="complete" if int(sys.argv[2]) == 0 else "failed", returncode=int(sys.argv[2]), finished_unix_s=time.time())
path.write_text(json.dumps(state,indent=2)+"\n")
PYEXIT
  echo "Setup exit $code; log: $setup_dir/console.log"
  return "$code"
}
trap setup_exit EXIT
# Setup and evaluation share a lock, including when a nondefault output root is used.
exec 9>"$repo_dir/logs/sim2sim/.gpu.lock"
if ! flock -n 9; then echo 'Another setup/evaluation process holds the GPU/runtime lock.' >&2; exit 1; fi
nvidia-smi | tee "$setup_dir/nvidia-smi.txt"
source scripts/source_common.sh
mkdir -p "$WORKSPACE_DIR"
# Set up system libraries once; retain the AMI GPU driver.
if [[ ! -f "$repo_dir/logs/sim2sim/setup/.system-ready" ]]; then
  sudo apt-get update
  # Boot-time unattended upgrades may still hold the dpkg frontend lock.
  sudo apt-get -o DPkg::Lock::Timeout=600 install -y git curl wget rsync tmux build-essential cmake pkg-config libgl1 libegl1 libvulkan1 libglib2.0-0t64 libxrender1 libxi6 libxrandr2 libxinerama1 libxcursor1 libglfw3 libosmesa6
  touch "$repo_dir/logs/sim2sim/setup/.system-ready"
fi
if [[ ! -x "$CONDA_ROOT/bin/conda" ]]; then
  curl -fL --retry 3 https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o "$WORKSPACE_DIR/miniconda-install.sh"
  bash "$WORKSPACE_DIR/miniconda-install.sh" -b -u -p "$CONDA_ROOT"
fi
# The checked-out Warp backend revision used by the training setup.
warp_commit=09ec1da
for target in isaacgym mjwarp; do
  if [[ $target == isaacgym ]]; then name=hsgym; python_version=3.8; else name=hsmujoco; python_version=3.10; fi
  env_dir="$CONDA_ROOT/envs/$name"
  fresh=false
  if [[ ! -x "$env_dir/bin/python" ]]; then
    "$CONDA_ROOT/bin/conda" create -y -p "$env_dir" --override-channels -c conda-forge "python=$python_version" pip
    fresh=true
  fi
  marker="$repo_dir/logs/sim2sim/setup/.$name-installing"
  if [[ $fresh == true || -f $marker ]]; then fresh=true; touch "$marker"; fi
  export PATH="$env_dir/bin:$PATH"
  export LD_LIBRARY_PATH="$env_dir/lib:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="$repo_dir/src/holosoma:${PYTHONPATH:-}"
  if [[ $fresh == true || $repair == true ]]; then
    "$CONDA_ROOT/bin/conda" install -y -p "$env_dir" --override-channels -c conda-forge libstdcxx-ng libiconv ffmpeg
    "$env_dir/bin/python" -m pip install --index-url https://pypi.org/simple 'pip<25.1' 'setuptools==75.3.2' 'wheel==0.45.1'
    "$env_dir/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu121 'torch==2.4.1'
    "$env_dir/bin/python" -m pip install --index-url https://pypi.org/simple -r scripts/sim2sim/requirements-runtime.txt
    if [[ $target == isaacgym ]]; then
      if [[ ! -d "$WORKSPACE_DIR/isaacgym/python" ]]; then
        archive=${ISAACGYM_ARCHIVE:-$WORKSPACE_DIR/IsaacGym_Preview_4_Package.tar.gz}
        if [[ ! -f "$archive" ]]; then curl -fL --retry 3 https://developer.nvidia.com/isaac-gym-preview-4 -o "$archive"; fi
        if ! tar -tzf "$archive" > "$setup_dir/isaacgym-archive-contents.txt"; then
          echo 'Isaac Gym download is not a tar archive. Obtain Preview 4 from NVIDIA, set ISAACGYM_ARCHIVE to its path, and rerun with --repair.' >&2
          exit 1
        fi
        tar -xzf "$archive" -C "$WORKSPACE_DIR"
      fi
      "$env_dir/bin/python" -m pip install --no-deps --no-build-isolation -e "$WORKSPACE_DIR/isaacgym/python"
    else
      "$env_dir/bin/python" -m pip install --index-url https://pypi.org/simple 'mujoco==3.3.7' 'mujoco-python-viewer==0.1.4'
      if [[ ! -d "$WORKSPACE_DIR/mujoco_warp/.git" ]]; then git clone https://github.com/google-deepmind/mujoco_warp.git "$WORKSPACE_DIR/mujoco_warp"; fi
      if [[ -n $(git -C "$WORKSPACE_DIR/mujoco_warp" status --porcelain) ]]; then
        echo 'Warp checkout has local changes; preserve or resolve them before setup.' >&2; exit 1
      fi
      git -C "$WORKSPACE_DIR/mujoco_warp" checkout "$warp_commit"
      "$env_dir/bin/python" -m pip install --no-deps -e "$WORKSPACE_DIR/mujoco_warp"
    fi
    # Deliberately install only evaluation dependencies; avoid the notebook/S3 resolver chain.
    "$env_dir/bin/python" -m pip install --no-deps --no-build-isolation -e src/holosoma
  fi
  if ! "$env_dir/bin/python" scripts/sim2sim/check_runtime.py --target "$target"; then
    echo "Runtime $name failed preflight. Inspect the log; rerun setup with --repair if dependencies are incomplete." >&2
    exit 1
  fi
  rm -f "$marker"
  "$env_dir/bin/python" -m pip freeze > "$setup_dir/$name-freeze.txt"
  "$env_dir/bin/python" scripts/sim2sim/runtime_info.py --target "$target" > "$setup_dir/$name-runtime.json"
done
"$CONDA_ROOT/envs/hsmujoco/bin/python" - "$CONDA_ROOT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
path=Path('logs/sim2sim/setup/runtime_paths.json')
path.write_text(json.dumps({'isaacgym':str(root/'envs/hsgym/bin/python'),'mjwarp':str(root/'envs/hsmujoco/bin/python')},indent=2)+'\n')
PY
"$CONDA_ROOT/envs/hsmujoco/bin/python" -m pytest --confcutdir=scripts/tests scripts/tests/test_sim2sim.py -q
printf 'Setup complete. Logs: %s\n' "$setup_dir"
