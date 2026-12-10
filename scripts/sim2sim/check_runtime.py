"""File-based import and CUDA preflight; run only on the evaluation machine."""
from __future__ import annotations

import argparse
import faulthandler
import shutil
import subprocess


def main():
    faulthandler.enable(all_threads=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["isaacgym", "mjwarp"], required=True)
    args = parser.parse_args()
    if args.target == "isaacgym":
        import isaacgym  # noqa: F401
        if shutil.which("ninja") is None:
            raise RuntimeError("Ninja is not on PATH; put the selected Conda environment's bin directory first")
        subprocess.run(["ninja", "--version"], check=True)
    import torch
    import onnxruntime
    import yaml
    from holosoma.config_values.simulator import DEFAULTS
    from holosoma.utils.simulator_config import set_simulator_type
    set_simulator_type(DEFAULTS[args.target])
    from holosoma.utils.helpers import get_class
    # Includes GymTorch's native extension build, which a base Gym import misses.
    get_class(DEFAULTS[args.target]._target_)
    from holosoma.evaluation.sim2sim_env import ControlledTransferEnv
    from holosoma.agents.fast_sac.fast_sac import Actor
    from holosoma.agents.fast_sac.fast_sac_utils import EmpiricalNormalization
    if args.target == "mjwarp":
        import mujoco
        import mujoco_warp
        import warp
        from holosoma.simulator.mujoco.backends import WARP_AVAILABLE
        if not WARP_AVAILABLE:
            raise RuntimeError("MuJoCo Warp backend is unavailable")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    print("Preflight passed:", args.target, "torch", torch.__version__, "GPU", torch.cuda.get_device_name(0))


if __name__ == "__main__":
    main()
