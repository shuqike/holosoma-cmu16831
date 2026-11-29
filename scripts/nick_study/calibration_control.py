"""Compare per-policy calibration with a gain selected on the other seeds."""

import csv
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from calibrate import GRID, loss
from deployment import SCENE, Controller, episode, inventory


def main():
    task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    family = "baseline" if task < 5 else "sem"
    seed = task % 5 + 1
    label = f"{family}_{seed}"
    directory = Path("logs/nick_overnight/calibration")
    data = {s: json.loads((directory / f"{family}_{s}.json").read_text()) for s in range(1, 6)}
    other = [record["calibration_errors"] for s, record in data.items() if s != seed]
    shared = min(GRID, key=lambda g: np.mean([x[str(g)] for x in other]))
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    model.opt.timestep = 0.005
    policy = Controller(label, inventory()[label])
    rows = []
    for command in [0.15, 0.5, 0.75, 1.0]:
        for reset in range(980001, 980011):
            for arm, gain in [
                ("identity", 1.0),
                ("fixed_high", 1.6),
                ("other_seeds", shared),
                ("selected", data[seed]["selected"]),
            ]:
                r, _ = episode(model, policy, reset, command, 1.0, 0.0, command_gain=gain)
                rows.append({**r, "arm": arm, "gain": gain, "loss": loss(r)})
    out = Path("logs/nick_overnight/calibration_control")
    out.mkdir(parents=True, exist_ok=True)
    with (out / (label + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
