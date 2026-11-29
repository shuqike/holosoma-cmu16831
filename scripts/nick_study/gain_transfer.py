"""For frozen CMA gaits, cross pose preparation with servo gains on the target robot."""

import csv
import os
from pathlib import Path

import mujoco
import numpy as np
from deployment import CMA, SCENE, Controller, episode
from g1env import G1Env, Perturbation, rollout


def main():
    label = os.environ["GAIT_LABEL"]
    path = CMA / (label + ".json")
    policy = Controller(label, path)
    target = mujoco.MjModel.from_xml_path(str(SCENE))
    target.opt.timestep = 0.005
    source_model = mujoco.MjModel.from_xml_path(str(Path(os.environ["MENAGERIE_DIR"]) / "unitree_g1/scene.xml"))
    src = np.array([source_model.actuator(n).id for n in policy.names])
    src_kp = source_model.actuator_gainprm[src, 0].copy()
    src_kd = -source_model.actuator_biasprm[src, 2].copy()
    target_pose = policy.pose.copy()
    target_kp, target_kd = policy.kp.copy(), policy.kd.copy()
    rows = []
    for reset in range(820001, 820011):
        env = G1Env(Perturbation(), v_cmd=0.5, episode_s=10, seed=reset, model_template=source_model)
        result = rollout(env, policy.gait)
        rows.append(
            dict(
                policy=label,
                reset=reset,
                model="source",
                pose="source",
                gains="source",
                fell=int(result["fell"]),
                distance=result["forward_m"],
                speed_mae=result["speed_err"],
            )
        )
        for pose_name, pose in [("target", target_pose), ("source", policy.action_pose)]:
            # action_pose preserves the learned controller offset in every condition.
            policy.pose = pose
            for gains, kp, kd in [("target", target_kp, target_kd), ("source", src_kp, src_kd)]:
                policy.kp, policy.kd = kp, kd
                row, _ = episode(target, policy, reset, 0.5, 1.0, 0.0)
                rows.append(
                    dict(
                        policy=label,
                        reset=reset,
                        model="target",
                        pose=pose_name,
                        gains=gains,
                        fell=row["fell"],
                        distance=row["distance"],
                        speed_mae=row["speed_mae"],
                    )
                )
    out = Path("logs/nick_overnight/gains")
    out.mkdir(exist_ok=True, parents=True)
    with (out / (label + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(label, len(rows))


if __name__ == "__main__":
    main()
