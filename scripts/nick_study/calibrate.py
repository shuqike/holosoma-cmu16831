"""Post-training, one-dimensional simulator search on a frozen velocity command.
Predeclared grid, calibration commands/resets and disjoint test commands/resets.
"""

import argparse
import csv
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from deployment import SCENE, Controller, episode, inventory

GRID = [1.0, 0.8, 1.2, 1.4, 1.6]
CONDITIONS = [("flat", 1.0, 0.0), ("push", 1.0, 0.5), ("stiffer", 1.25, 0.0)]


def loss(r):
    # After a fall, assign zero forward velocity for the remaining test horizon.
    return (r["seconds"] * r["speed_mae"] + (10 - r["seconds"]) * r["command"]) / 10


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warp-endpoint", action="store_true", help="Repeat calibration on a new 15-minute Warp actor")
    args = parser.parse_args()
    task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    root = Path("logs/nick_overnight")
    if args.warp_endpoint:
        label = f"warp_{task}"
        (run,) = (root / "gpu").glob(f"*_{task}")
        checkpoint = json.loads((run / "endpoint.json").read_text())["checkpoint"]
        (actor,) = (run / "train").rglob(Path(checkpoint).with_suffix(".onnx").name)
        policy = Controller(label, actor, run / "frozen/holosoma_config.yaml")
        out = root / "warp_calibration"
    else:
        label = ("baseline" if task < 5 else "sem") + "_" + str(task % 5 + 1)
        policy = Controller(label, inventory()[label])
        out = root / "calibration"
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    model.opt.timestep = 0.005
    means = {}
    rows = []
    for gain in GRID:
        scores = []
        for speed in [0.3, 0.6]:
            for reset in range(910001, 910005):
                r, _ = episode(model, policy, reset, speed, 1.0, 0.0, command_gain=gain)
                scores.append(loss(r))
                rows.append(
                    {
                        **r,
                        "split": "calibration",
                        "arm": "grid",
                        "condition": "flat",
                        "command_gain": gain,
                        "loss": loss(r),
                    }
                )
        means[gain] = float(np.mean(scores))
    best = min(GRID, key=means.get)
    out.mkdir(exist_ok=True, parents=True)
    arms = [("identity", 1.0), ("fixed", 1.2), ("selected", best)]
    if args.warp_endpoint:
        arms.append(("fixed_high", 1.6))
    for speed in [0.5, 0.75]:
        for name, k, push in CONDITIONS:
            for reset in range(930001, 930011):
                for arm, gain in arms:
                    trace = (speed, name, reset) == (0.5, "flat", 930001) and label == "baseline_1"
                    r, q = episode(model, policy, reset, speed, k, push, trace, command_gain=gain)
                    rows.append(
                        {**r, "split": "test", "arm": arm, "condition": name, "command_gain": gain, "loss": loss(r)}
                    )
                    if trace:
                        np.save(out / (arm + ".npy"), q)
    (out / (label + ".json")).write_text(json.dumps(dict(selected=best, calibration_errors=means)))
    with (out / (label + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(label, best, means)


if __name__ == "__main__":
    main()
