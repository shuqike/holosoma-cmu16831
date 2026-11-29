"""External check on the fresh three-seed Warp endpoints using fixed feedback gains."""

import csv
import hashlib
import json
import os
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
from calibrate import loss
from deployment import SCENE, Controller, episode
from steering import steer


class ExportedGait(Controller):
    def __init__(self, path, config):
        super().__init__("cma", None, config)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.export = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.sha = hashlib.sha256(path.read_bytes()).hexdigest()

    def action(self, d, t, vx, q, dq, yaw_command=0.0):
        rotation = d.xmat[1].reshape(3, 3)
        quat_xyzw = d.qpos[[4, 5, 6, 3]]
        angular_world = rotation @ d.qvel[3:6]
        phase = 2 * np.pi * t + np.array([0, np.pi])
        state = np.r_[quat_xyzw, d.qvel[:3], angular_world, phase, vx, 0, yaw_command]
        action = self.export.run(["action"], {"state": state.astype(np.float32)[None]})[0][0]
        return self.pose + self.scale * action


def main():
    seed = int(os.environ["SLURM_ARRAY_TASK_ID"])
    root = Path("logs/nick_overnight")
    (run,) = (root / "gpu").glob(f"*_{seed}")
    checkpoint = json.loads((run / "endpoint.json").read_text())["checkpoint"]
    (actor,) = (run / "train").rglob(Path(checkpoint).with_suffix(".onnx").name)
    config = run / "frozen/holosoma_config.yaml"
    out = root / "warp_transfer"
    actor_policy = Controller("fastsac", actor, config)
    gait = ExportedGait(out / f"cma_{seed}.onnx", config)
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    model.opt.timestep = 0.005
    steer_path = partial(steer, cross_track=0.65)
    arms = [
        (gait, "raw", 1.0, None),
        (actor_policy, "raw", 1.0, None),
        (actor_policy, "gain", 1.6, None),
        (actor_policy, "path", 1.0, steer_path),
        (actor_policy, "gain_path", 1.6, steer_path),
    ]
    rows = []
    for command in (0.5, 0.6, 0.75):
        for push in (0.0, 0.5):
            for reset in range(1010001, 1010011):
                for policy, arm, gain, steering in arms:
                    save_trace = (seed, command, push, reset) == (11, 0.6, 0.0, 1010001) and arm in {"raw", "gain_path"}
                    row, trajectory = episode(
                        model,
                        policy,
                        reset,
                        command,
                        1.0,
                        push,
                        trace=save_trace,
                        command_gain=gain,
                        steering=steering,
                        measure_work=True,
                    )
                    rows.append({**row, "seed": seed, "arm": arm, "loss": loss(row)})
                    if save_trace:
                        np.save(out / f"{policy.label}_{arm}.npy", trajectory)
    with (out / f"seed_{seed}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
