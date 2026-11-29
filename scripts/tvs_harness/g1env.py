"""Shared evaluation harness for the Unitree G1 (MuJoCo CPU).

Controller interface (every method implements this):
    controller.reset(env)                  -> None
    controller.act(obs: dict) -> np.ndarray  (29 joint-position offsets, rad, added to NOMINAL_POSE)

Control rate is fixed at 50 Hz (CONTROL_DT = 0.02 s) regardless of the physics timestep.
"""
from __future__ import annotations

import copy
import os
import time
from collections import deque
from dataclasses import dataclass, field

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# Unitree G1 model from MuJoCo Menagerie (https://github.com/google-deepmind/mujoco_menagerie), not vendored here:
# set MENAGERIE_DIR to a local checkout.
SCENE = os.path.join(os.environ.get("MENAGERIE_DIR", os.path.join(HERE, "mujoco_menagerie")), "unitree_g1", "scene.xml")

CONTROL_DT = 0.02
GRAVITY = 9.81

# Bent-knee nominal pose (Menagerie's "stand" key is all zeros = locked straight legs).
# Values follow the default angles commonly used for G1 locomotion (hip -0.1, knee 0.3, ankle -0.2).
NOMINAL = {
    "hip_pitch": -0.1, "knee": 0.3, "ankle_pitch": -0.2,
    "elbow": 0.9, "shoulder_pitch": 0.2,
}


@dataclass
class Perturbation:
    """Simulator settings varied in the sensitivity study (RQ2). Defaults = Menagerie model as shipped."""
    friction_scale: float = 1.0      # multiplies sliding friction of all geoms (feet use 0.6 by default)
    timestep: float = 0.002          # physics timestep (s)
    contact_timeconst: float = 0.02  # solref[0] for all geoms (contact softness)
    kp_scale: float = 1.0            # actuator stiffness scale (damping scaled by sqrt to keep damping ratio)
    action_delay: int = 0            # delay in control steps (x 20 ms)
    torso_payload: float = 0.0       # extra mass on torso (kg)

    def label(self) -> str:
        d = Perturbation()
        diffs = [f"{k}={v}" for k, v in self.__dict__.items() if v != getattr(d, k)]
        return ",".join(diffs) if diffs else "nominal"


@dataclass
class Episode:
    """Per-step logs used to compute metrics."""
    t: list = field(default_factory=list)
    xy: list = field(default_factory=list)
    vx: list = field(default_factory=list)
    vy: list = field(default_factory=list)
    power: list = field(default_factory=list)
    contact: list = field(default_factory=list)      # (left, right) booleans
    foot_speed: list = field(default_factory=list)   # horizontal speed of (left, right) foot sites


class G1Env:
    def __init__(self, pert: Perturbation | None = None, v_cmd: float = 0.5, episode_s: float = 10.0, seed: int = 0, *, model_template=None):
        self.pert = pert or Perturbation()
        self.v_cmd = v_cmd
        self.episode_s = episode_s
        self.rng = np.random.default_rng(seed)
        if not os.path.exists(SCENE):
            raise FileNotFoundError(f"{SCENE} not found: set MENAGERIE_DIR to a mujoco_menagerie checkout")
        self.m = mujoco.MjModel.from_xml_path(SCENE) if model_template is None else copy.copy(model_template)
        self._apply_perturbation()
        self.d = mujoco.MjData(self.m)
        self.n_sub = max(1, int(round(CONTROL_DT / self.m.opt.timestep)))
        m = self.m
        self.act_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
        self.act_qadr = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        self.act_dadr = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        self.lo, self.hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
        self.nominal = np.zeros(m.nu)
        for i, n in enumerate(self.act_names):
            for k, v in NOMINAL.items():
                if n.endswith(k + "_joint"):
                    self.nominal[i] = v
        self.idx = {n.replace("_joint", ""): i for i, n in enumerate(self.act_names)}
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.foot_body = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link") for s in ("left", "right")]
        self.foot_site = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{s}_foot") for s in ("left", "right")]
        self.pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.mass = float(m.body_mass.sum())

    # ---------------------------------------------------------------- setup
    def _apply_perturbation(self):
        p, m = self.pert, self.m
        m.opt.timestep = p.timestep
        m.geom_friction[:, 0] *= p.friction_scale
        m.geom_solref[:, 0] = p.contact_timeconst
        m.actuator_gainprm[:, 0] *= p.kp_scale
        m.actuator_biasprm[:, 1] *= p.kp_scale
        m.actuator_biasprm[:, 2] *= np.sqrt(p.kp_scale)
        if p.torso_payload:
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
            m.body_mass[b] += p.torso_payload

    def reset(self):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 0.80
        d.qpos[self.act_qadr] = self.nominal + self.rng.normal(0, 0.01, m.nu)
        d.ctrl[:] = self.nominal
        mujoco.mj_forward(m, d)
        # let the robot settle onto the ground with the nominal pose (not counted in the episode)
        for _ in range(int(0.5 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        self.t0 = d.time
        self.queue = deque([np.zeros(m.nu)] * self.pert.action_delay)
        self.ep = Episode()
        self.physics_steps = 0
        return self.obs()

    # ---------------------------------------------------------------- obs / step
    def obs(self) -> dict:
        d = self.d
        q = d.qpos[3:7]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3, 3)
        return {
            "t": d.time - self.t0,
            "q": d.qpos[self.act_qadr] - self.nominal,
            "dq": d.qvel[self.act_dadr].copy(),
            "gravity_body": R.T @ np.array([0, 0, -1.0]),   # projected gravity (x: forward lean, y: lateral lean)
            "ang_vel": d.qvel[3:6].copy(),
            "lin_vel_body": R.T @ d.qvel[0:3],
            "height": d.qpos[2],
            "v_cmd": self.v_cmd,
        }

    def _foot_contacts(self):
        c = [False, False]
        d, m = self.d, self.m
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if self.floor not in (g1, g2):
                continue
            b = m.geom_bodyid[g2 if g1 == self.floor else g1]
            for k in range(2):
                if b == self.foot_body[k]:
                    c[k] = True
        return c

    def step(self, action: np.ndarray):
        m, d = self.m, self.d
        self.queue.append(np.asarray(action, float))
        a = self.queue.popleft()
        d.ctrl[:] = np.clip(self.nominal + a, self.lo, self.hi)
        pw = 0.0
        for _ in range(self.n_sub):
            mujoco.mj_step(m, d)
            pw += np.abs(d.actuator_force * d.qvel[self.act_dadr]).sum()
        self.physics_steps += self.n_sub
        e = self.ep
        e.t.append(d.time - self.t0)
        e.xy.append(d.qpos[0:2].copy())
        e.vx.append(d.qvel[0]); e.vy.append(d.qvel[1])
        e.power.append(pw / self.n_sub)
        e.contact.append(self._foot_contacts())
        fs = []
        for s in self.foot_site:
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, s, vel, 0)
            fs.append(np.hypot(vel[3], vel[4]))
        e.foot_speed.append(fs)
        fell = self.fallen()
        done = fell or (d.time - self.t0) >= self.episode_s
        return self.obs(), done, fell

    def fallen(self) -> bool:
        g = self.obs()["gravity_body"]
        return self.d.qpos[2] < 0.45 or g[2] > -0.5   # pelvis low or tilted > 60 deg


# -------------------------------------------------------------------- metrics
def gait_metrics(env: G1Env, fell: bool) -> dict:
    e = env.ep
    T = e.t[-1] if e.t else 0.0
    xy = np.array(e.xy) if e.xy else np.zeros((1, 2))
    dist = float(xy[-1, 0] - xy[0, 0])
    vx = np.array(e.vx)
    out = {
        "fell": bool(fell), "survival_s": T, "forward_m": dist,
        "mean_vx": dist / T if T > 0 else 0.0,
        "lateral_drift_m": float(abs(xy[-1, 1] - xy[0, 1])),
        "speed_err": float(np.mean(np.abs(vx - env.v_cmd))) if len(vx) else np.nan,
    }
    energy = float(np.sum(e.power) * CONTROL_DT)
    out["cost_of_transport"] = energy / (env.mass * GRAVITY * dist) if dist > 0.5 else np.nan

    C = np.array(e.contact, bool) if e.contact else np.zeros((0, 2), bool)
    FS = np.array(e.foot_speed) if e.foot_speed else np.zeros((0, 2))
    out["foot_slip_mps"] = float(FS[C].mean()) if C.any() else np.nan

    # touchdowns: contact onset after >= 2 control steps (40 ms) of swing
    tds = []
    for k in range(2):
        air = 0
        for i in range(len(C)):
            if not C[i, k]:
                air += 1
            else:
                if air >= 2 and i > 0:
                    tds.append((e.t[i], k))
                air = 0
    tds.sort()
    steps_l, steps_r = [], []        # step time ending on left / right touchdown, alternating feet only
    for (t0, k0), (t1, k1) in zip(tds, tds[1:]):
        if k0 != k1:
            (steps_l if k1 == 0 else steps_r).append(t1 - t0)
    allst = np.array(steps_l + steps_r)
    out["n_steps"] = int(len(allst))
    out["step_time_s"] = float(allst.mean()) if len(allst) >= 4 else np.nan
    out["step_time_cv"] = float(allst.std() / allst.mean()) if len(allst) >= 4 else np.nan
    if len(steps_l) >= 2 and len(steps_r) >= 2:
        L, R = np.mean(steps_l), np.mean(steps_r)
        out["step_symmetry_index"] = float(2 * abs(L - R) / (L + R))   # Robinson et al. 1987 symmetry index
    else:
        out["step_symmetry_index"] = np.nan
    out["double_support_frac"] = float((C[:, 0] & C[:, 1]).mean()) if len(C) else np.nan
    out["physics_steps"] = env.physics_steps
    return out


def rollout(env: G1Env, controller) -> dict:
    obs = env.reset()
    controller.reset(env)
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    act_time = 0.0
    done, fell = False, False
    while not done:
        ta = time.perf_counter()
        a = controller.act(obs)
        act_time += time.perf_counter() - ta
        obs, done, fell = env.step(a)
    res = gait_metrics(env, fell)
    res["wall_s"] = time.perf_counter() - t_wall
    res["cpu_s"] = time.process_time() - t_cpu
    res["controller_s_per_step"] = act_time / max(1, len(env.ep.t))   # online compute (matters for MPC)
    return res
