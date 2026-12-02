# Source inside WSL: activates the hsmujoco env (team repo, mujoco-fix branch) for MuJoCo Warp runs.
cd $HOME/holosoma-team
source scripts/source_mujoco_setup.sh > /dev/null 2>&1
# WSL: libcuda.so lives in /usr/lib/wsl/lib
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:${LD_LIBRARY_PATH}
