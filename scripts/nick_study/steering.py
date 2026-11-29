"""Test whether heading and cross-track feedback reduce drift after speed calibration."""

import csv
import json
import os
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
from calibrate import loss
from deployment import SCENE, Controller, episode, inventory


def steer(state, start, cross_track):
    # World x is the reference path. The first column of the pelvis rotation
    # gives the robot's forward direction in world coordinates.
    rotation = state.xmat[1].reshape(3, 3)
    heading = np.arctan2(rotation[1, 0], rotation[0, 0])
    y_error = state.qpos[1] - start[1]
    return float(np.clip(-1.2 * heading - cross_track * y_error, -0.5, 0.5))


def main():
    task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    label = f"{'baseline' if task < 5 else 'sem'}_{task % 5 + 1}"
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    model.opt.timestep = 0.005
    policy = Controller(label, inventory()[label])
    root = Path("logs/nick_overnight")
    gain = json.loads((root / "calibration" / f"{label}.json").read_text())["selected"]
    arms = [
        ("raw", 1.0, None),
        ("raw_heading", 1.0, partial(steer, cross_track=0.0)),
        ("raw_path", 1.0, partial(steer, cross_track=0.65)),
        ("calibrated", gain, None),
        ("heading", gain, partial(steer, cross_track=0.0)),
        ("path", gain, partial(steer, cross_track=0.65)),
    ]
    rows = []
    out = root / "steering_factorial"
    out.mkdir(parents=True, exist_ok=True)
    for command in (0.5, 0.75):
        for push in (0.0, 0.5):
            for reset in range(990001, 990011):
                for arm, multiplier, steering in arms:
                    save_trace = label == "baseline_1" and (command, push, reset) == (0.5, 0.5, 990001)
                    row, trace = episode(
                        model,
                        policy,
                        reset,
                        command,
                        1.0,
                        push,
                        trace=save_trace,
                        command_gain=multiplier,
                        steering=steering,
                        measure_work=True,
                    )
                    rows.append({**row, "arm": arm, "gain": multiplier, "loss": loss(row)})
                    if save_trace:
                        np.save(out / f"{arm}.npy", trace)
    with (out / f"{label}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
