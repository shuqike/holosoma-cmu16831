"""Frozen G1 policies on the same Holosoma MuJoCo flat scene. Run from repository root."""

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tvs_harness"))
from controllers import ParamGait
from g1env import NOMINAL

MODELS = Path("logs/frozen_comparison/budget_1800s")
SCENE = Path("src/holosoma/holosoma/data/robots/g1/scenes/scene_g1_29dof_wbt_plane.xml")
RELEASE = Path("src/holosoma_inference/holosoma_inference/models/loco/g1_29dof/fastsac_g1_29dof.onnx")
CMA = Path("docs/train_vs_search/nick_stiffness/controllers")
OUT = Path("logs/nick_overnight/deployment")
CONDITIONS = [(0.3, 1.0, 0.0), (0.5, 1.0, 0.0), (0.8, 1.0, 0.0), (0.5, 0.75, 0.0), (0.5, 1.25, 0.0), (0.5, 1.0, 0.5)]


def inventory():
    models = {"released": RELEASE, "stand": None}
    for model in sorted(MODELS.glob("*/*.onnx")):
        label = re.search(r"(baseline|sem)_seed(\d+)$", model.parent.name)
        if label and model.stem == "model_0010000":
            models[f"{label[1]}_{label[2]}"] = model
    for model in sorted(CMA.glob("*.json")):
        models[model.stem] = model
    return models


class Controller:
    def __init__(self, label, path, config_path=None):
        self.label = label
        self.session = self.gait = None
        config = config_path
        if config is None:
            if path and path.parent.parent == MODELS:
                config = path.parent / "holosoma_config.yaml"
            else:
                config = next(MODELS.glob("*baseline_seed1/holosoma_config.yaml"))
        with config.open() as f:
            self.config = yaml.safe_load(f)
        robot = self.config["robot"]
        self.names = robot["dof_names"]
        self.pose = np.array([robot["init_state"]["default_joint_angles"][n] for n in self.names])
        self.scale = robot["control"]["action_scale"]
        self.terms = self.config["observation"]["groups"]["actor_obs"]["terms"]
        self.action_pose = self.pose.copy()
        self.sha = hashlib.sha256(path.read_bytes()).hexdigest() if path else "none"
        gains = robot["control"]

        def ordered_gain(key):
            return np.array([next(value for part, value in gains[key].items() if part in n) for n in self.names])

        self.kp, self.kd = ordered_gain("stiffness"), ordered_gain("damping")
        if path and path.suffix == ".onnx":
            opt = ort.SessionOptions()
            opt.intra_op_num_threads = opt.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
            meta = self.session.get_modelmeta().custom_metadata_map
            assert json.loads(meta["dof_names"]) == self.names
            assert np.allclose(json.loads(meta["kp"]), self.kp) and np.allclose(json.loads(meta["kd"]), self.kd)
            assert self.session.get_inputs()[0].shape == [1, 100] and self.session.get_outputs()[0].shape == [1, 29]
            if path.parent.parent == MODELS:
                assert self.config["simulator"]["config"]["name"] == "isaacgym" and int(meta["iteration"]) in (
                    9999,
                    10000,
                )
        elif path:
            self.gait = ParamGait(json.loads(path.read_text())["theta"])
            self.action_pose = np.array(
                [next((v for k, v in NOMINAL.items() if n.endswith(k + "_joint")), 0.0) for n in self.names]
            )

    def action(self, d, t, vx, q, dq, yaw_command=0.0):
        rot = d.xmat[1].reshape(3, 3)
        gravity = -rot[2]
        if self.gait:
            obs = dict(t=t, v_cmd=vx, gravity_body=gravity, ang_vel=d.qvel[3:6], lin_vel_body=rot.T @ d.qvel[:3])
            return self.action_pose + self.gait.act(obs)
        if self.session is None:
            return self.pose
        phase = (2 * np.pi * t + np.array([0.0, np.pi])) if vx else np.full(2, np.pi)
        values = dict(
            actions=self.previous,
            base_ang_vel=d.qvel[3:6],
            command_ang_vel=[yaw_command],
            command_lin_vel=[vx, 0.0],
            cos_phase=np.cos(phase),
            dof_pos=q - self.pose,
            dof_vel=dq,
            projected_gravity=gravity,
            sin_phase=np.sin(phase),
        )
        assert values.keys() == self.terms.keys()
        obs = np.concatenate([np.asarray(values[k]) * self.terms[k]["scale"] for k in sorted(values)])
        self.previous = np.clip(
            self.session.run(["action"], {"actor_obs": obs[None].astype(np.float32)})[0][0], -100, 100
        )
        return self.pose + self.scale * self.previous


def episode(
    model,
    policy,
    reset,
    command,
    stiffness,
    push,
    trace=False,
    command_gain=1.0,
    planner=None,
    steering=None,
    measure_work=False,
):
    if measure_work and planner is not None:
        raise ValueError("Work measurement requires advancing only the real trajectory")
    d = mujoco.MjData(model)
    aids = np.array([model.actuator(n).id for n in policy.names])
    joints = model.actuator_trnid[aids, 0]
    qidx, vidx = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    assert len(set(qidx)) == 29 and model.body("pelvis").id == 1
    policy.previous = np.zeros(29)
    if policy.gait:
        policy.gait.reset(
            SimpleNamespace(m=model, idx={n.removesuffix("_joint"): i for i, n in enumerate(policy.names)})
        )
    kp, kd = policy.kp * stiffness, policy.kd * np.sqrt(stiffness)
    d.qpos[2] = 0.80
    d.qpos[qidx] = policy.pose + np.random.default_rng(reset).normal(0, 0.01, 29)
    mujoco.mj_forward(model, d)
    torque_limits = model.actuator_ctrlrange[aids].T
    joint_limits = model.jnt_range[joints].T
    work_j = 0.0

    def advance(state, target):
        nonlocal work_j
        state.ctrl[aids] = np.clip(kp * (target - state.qpos[qidx]) - kd * state.qvel[vidx], *torque_limits)
        if measure_work:
            before = state.qvel[vidx]
        mujoco.mj_step(model, state)
        if measure_work:
            joint_speed = (before + state.qvel[vidx]) * 0.5
            work_j += float(np.abs(state.qfrc_actuator[vidx] * joint_speed).sum()) * model.opt.timestep

    def tick(state, step, gain):
        yaw_command = steering(state, start) if steering is not None else 0.0
        target = policy.action(
            state, step * 0.02, min(1.0, command * gain), state.qpos[qidx], state.qvel[vidx], yaw_command
        )
        target = np.clip(target, *joint_limits)
        for _ in range(4):
            advance(state, target)

    for _ in range(100):  # 0.5 s common stance preparation
        advance(d, policy.pose)
    work_j = 0.0
    sum_y_squared = 0.0
    start = d.qpos[:2].copy()
    coords = []
    velocities = []
    fell = False
    for i in range(500):
        if i == 150:
            d.qvel[1] += push
            mujoco.mj_forward(model, d)
        if planner is not None:
            command_gain = planner(d, policy, i, command, tick)
        tick(d, i, command_gain)
        if measure_work:
            sum_y_squared += (d.qpos[1] - start[1]) ** 2
        if not np.isfinite(d.qpos).all() or d.time < (i + 1) * 0.02:
            raise ValueError("Non-finite or auto-reset simulation")
        if trace:
            coords.append(d.qpos.copy())
        velocities.append(d.qvel[0])
        fell = d.qpos[2] < 0.45 or d.xmat[1].reshape(3, 3)[2, 2] < 0.5
        if fell:
            break
    duration = (i + 1) * 0.02
    row = dict(
        policy=policy.label,
        sha256=policy.sha,
        reset=reset,
        command=command,
        stiffness=stiffness,
        push=push,
        seconds=round(duration, 2),
        fell=int(fell),
        distance=d.qpos[0] - start[0],
        lateral=d.qpos[1] - start[1],
        speed_mae=np.mean(np.abs(np.array(velocities) - command)),
    )
    if measure_work:
        row.update(abs_joint_work_j=work_j, lateral_rms_m=np.sqrt(sum_y_squared / (i + 1)))
    return row, coords


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    models = inventory()
    ctrl = Controller(args.label, models[args.label])
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    m.opt.timestep = 0.005
    out = OUT / ("smoke" if args.smoke else "full")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for command, kp, push in [(0.5, 1.0, 0.0)] if args.smoke else CONDITIONS:
        for seed in range(820001, 820002 if args.smoke else 820011):
            trace = (command, kp, push, seed) == (0.5, 1.0, 0.0, 820001)
            row, q = episode(m, ctrl, seed, command, kp, push, trace)
            rows.append(row)
            if trace:
                np.save(out / (args.label + ".npy"), np.array(q))
    with (out / (args.label + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(args.label, len(rows), rows[0], flush=True)


if __name__ == "__main__":
    main()
