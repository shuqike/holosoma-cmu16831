"""Receding-horizon command selection for a frozen policy in a known simulator."""

import csv
import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np
from calibrate import GRID, loss
from deployment import SCENE, Controller, episode, inventory


class Planner:
    def __init__(self, model, horizon, grid=GRID):
        self.model = model
        self.scratch = mujoco.MjData(model)
        self.horizon = horizon
        self.grid = grid
        self.times = []
        self.steps = 0
        self.gain = 1.0

    def __call__(self, d, policy, index, command, tick):
        if index % 25:
            return self.gain
        start = time.perf_counter()
        prev = policy.previous.copy()
        scores = []
        for candidate in self.grid:
            mujoco.mj_copyData(self.scratch, self.model, d)
            policy.previous = prev.copy()
            cost = 0.0
            for j in range(self.horizon):
                tick(self.scratch, index + j, candidate)
                self.steps += 1
                cost += abs(self.scratch.qvel[0] - command)
                if self.scratch.qpos[2] < 0.45 or self.scratch.xmat[1, 8] < 0.5:
                    cost += (self.horizon - j - 1) * command
                    break
            scores.append(cost)
        policy.previous = prev
        self.gain = self.grid[int(np.argmin(scores))]
        self.times.append((time.perf_counter() - start) * 1000)
        return self.gain


def main():
    seed = int(os.environ["SLURM_ARRAY_TASK_ID"])
    label = f"baseline_{seed}"
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    model.opt.timestep = 0.005
    policy = Controller(label, inventory()[label])
    frozen = json.loads(Path(f"logs/nick_overnight/calibration/{label}.json").read_text())["selected"]
    # A single-candidate planner must leave the real policy and physical trajectory unchanged.
    row, reference = episode(model, policy, 960000, 0.5, 1.0, 0.5, True)
    row2, identity = episode(model, policy, 960000, 0.5, 1.0, 0.5, True, planner=Planner(model, 5, [1.0]))
    assert row == row2 and np.array_equal(reference, identity)
    rows = []
    for cmd in [0.5, 0.75]:
        for push in [0.0, 0.5]:
            for reset in range(960001, 960006):
                for arm in ["raw", "calibrated", "online_5", "online_25"]:
                    planner = None
                    if arm.startswith("online"):
                        planner = Planner(model, int(arm.split("_")[1]))
                    row, _ = episode(
                        model,
                        policy,
                        reset,
                        cmd,
                        1.0,
                        push,
                        command_gain=frozen if arm == "calibrated" else 1.0,
                        planner=planner,
                    )
                    rows.append(
                        {
                            **row,
                            "arm": arm,
                            "loss": loss(row),
                            "extra_steps": planner.steps if planner else 0,
                            "planning_ticks": len(planner.times) if planner else 0,
                            "median_plan_ms": np.median(planner.times) if planner else 0.0,
                            "p95_plan_ms": np.percentile(planner.times, 95) if planner else 0.0,
                            "deadline_misses": sum(t > 20.0 for t in planner.times) if planner else 0,
                        }
                    )
    out = Path("logs/nick_overnight/online")
    out.mkdir(parents=True, exist_ok=True)
    with (out / (label + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
