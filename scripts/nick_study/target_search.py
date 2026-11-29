"""Does adapting directly on the target rescue the frozen source gait?"""

import csv
import json
import os
from multiprocessing import set_start_method
from pathlib import Path

import mujoco
import numpy as np
from deployment import CMA, SCENE, Controller, ParamGait, episode

SNAPSHOTS = [0, 5, 15, 30]
COMMAND = 0.5


def score(job):
    theta, generation = job
    policy.gait = ParamGait(theta)
    rewards = []
    steps = 0
    for j in range(4):
        row, _ = episode(model, policy, 40000 + 4 * generation + j, COMMAND, 1.0, 0.0)
        # Integrating over survival makes falling early costly; lateral drift is in meters.
        rewards.append(row["seconds"] * (1.5 - min(2.0, row["speed_mae"] / COMMAND)) - abs(row["lateral"]))
        steps += int(round(row["seconds"] / model.opt.timestep))
    return float(np.mean(rewards)), steps, {"forward_m": row["distance"], "fell": row["fell"]}


def main():
    import train_cma

    global model, policy
    task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    seed = [11, 22, 33][task % 3]
    mode = "source" if task < 3 else "cold"
    path = CMA / f"nominal_{seed}.json"
    policy = Controller(f"{mode}_{seed}", path)
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    model.opt.timestep = 0.005
    init = json.loads(path.read_text())["theta"] if mode == "source" else np.zeros(15).tolist()
    states = {0: {"theta": init, "wall_s": 0.0, "physics_steps": 0}}

    def save(gen, best, record):
        if gen in SNAPSHOTS:
            states[gen] = {
                "theta": best[1].tolist(),
                "wall_s": record["wall_s"],
                "physics_steps": record["physics_steps"],
            }

    train_cma.fitness = score
    train_cma.cma_es(30, 24, sigma=0.15, seed=seed, init=init, on_generation=save)
    out = Path("logs/nick_overnight/adapt")
    out.mkdir(parents=True, exist_ok=True)
    label = f"{mode}_{seed}"
    (out / (label + ".json")).write_text(json.dumps(states))
    rows = []
    for gen, state in states.items():
        policy.gait = ParamGait(state["theta"])
        for reset in range(820001, 820011):
            row, trace = episode(model, policy, reset, COMMAND, 1.0, 0.0, gen == 30 and reset == 820001)
            if trace:
                np.save(out / (label + ".npy"), trace)
            row.pop("sha256")  # this is an adapted policy, not the source parameter file
            rows.append(
                {
                    **row,
                    "generation": gen,
                    "seed": seed,
                    "initialization": mode,
                    "physics_steps": state["physics_steps"],
                    "wall_s": state["wall_s"],
                }
            )
    with (out / (label + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    set_start_method("fork")
    main()
