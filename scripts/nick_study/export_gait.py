"""Export the 24-parameter Warp policy itself for frozen native-CPU inference."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import torch
import yaml
from holosoma.agents.cma_es.policies import GaitPolicy


class GaitInputs(torch.nn.Module):
    def __init__(self, config, state):
        super().__init__()
        robot = config["robot"]
        control = robot["control"]
        assert not control["action_scales_by_effort_limit_over_p_gain"]
        self.register_buffer("theta", torch.tensor(state["mean_params"])[None])
        self.base = SimpleNamespace(
            device="cpu", num_envs=1, dof_names=robot["dof_names"], action_scales=control["action_scale"]
        )
        self.gait = GaitPolicy(self.base, torch.tensor(state["action_bound"]))

    def forward(self, state):
        # Quaternion xyzw, world-frame linear/angular velocities, left/right
        # clock phases, then body-frame velocity and yaw commands.
        self.base.base_quat = state[:, :4]
        self.base.simulator = SimpleNamespace(robot_root_states=torch.cat([state[:, :3] * 0, state[:, :10]], dim=1))
        phases = SimpleNamespace(phase=state[:, 10:12])
        self.base.command_manager = SimpleNamespace(get_state=lambda name: phases, commands=state[:, 12:15])
        return self.gait.act(self.theta, None, self.base)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    state = json.loads((args.run / "cma/cma_state.json").read_text())
    config = yaml.safe_load((args.run / "frozen/holosoma_config.yaml").read_text())
    module = GaitInputs(config, state).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            module,
            torch.zeros(1, 15),
            str(args.output),
            opset_version=17,
            input_names=["state"],
            output_names=["action"],
        )
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        session = ort.InferenceSession(str(args.output), opt, providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(161831)
        for k in range(50):
            x = rng.standard_normal((1, 15)).astype(np.float32)
            x[:, :4] /= np.linalg.norm(x[:, :4])
            if k % 2 == 0:
                x[:, 12:15] = 0
            expected = module(torch.from_numpy(x)).numpy()
            got = session.run(["action"], {"state": x})[0]
            np.testing.assert_allclose(expected, got, rtol=1e-5, atol=2e-6)
    print(f"Validated {args.output} against GaitPolicy on 50 random states")


if __name__ == "__main__":
    main()
