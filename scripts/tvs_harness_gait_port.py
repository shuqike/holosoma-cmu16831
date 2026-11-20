"""Fixed-command evaluation of the CMA-ES gait (tvs_harness/controllers.py ParamGait) inside Holosoma's environment.

Same env, commands, conditions and metrics as tvs_fixed_cmd_eval.py; only the controller changes. The FastSAC
checkpoint passed with --checkpoint is used only to load the experiment config (env, terrain, robot); its actor
is never called.

Porting (no re-tuning, the CMA-ES parameters are used as trained):
  * same inputs as in the harness: time since episode start, projected gravity, body angular and linear velocity,
    forward speed command (Holosoma's command vx; the gait has no input for vy or yaw rate)
  * the gait outputs joint-angle offsets from the harness's own nominal pose (hip -0.1, knee 0.3, ankle -0.2,
    elbow 0.9, shoulder 0.2 rad). The joint target is converted to Holosoma's action so that Holosoma's PD
    controller aims at exactly the same joint angle:  action = (nominal + offset - default_dof_pos) / action_scale
  * everything else is Holosoma's: robot model, PD gains (much softer than Menagerie's kp=500), torque limits,
    action delay, mass/friction/gain randomisation, terrain, pushes, termination rule.

Usage: python scripts/tvs_harness_gait_port.py <out.json> <cma_gait.json> --checkpoint=... [eval_agent args]
"""
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tvs_harness"))

import tvs_fixed_cmd_eval as fce  # noqa: E402
from controllers import GAIT_PARAMS  # noqa: E402
from holosoma.managers.observation.terms.locomotion import (  # noqa: E402
    get_base_ang_vel, get_base_lin_vel, get_projected_gravity)

THETA_FILE = sys.argv.pop(2)
theta = json.load(open(THETA_FILE))["theta"]
P = {n: o + s * theta[i] for i, (n, s, o) in enumerate(GAIT_PARAMS)}
NOMINAL = {"hip_pitch": -0.1, "knee": 0.3, "ankle_pitch": -0.2, "elbow": 0.9, "shoulder_pitch": 0.2}
_cache = {}


def _setup(base):
    names = list(base.dof_names)
    idx = {n.replace("_joint", ""): i for i, n in enumerate(names)}
    nom = torch.zeros(len(names), device=base.device)
    for i, n in enumerate(names):
        for k, v in NOMINAL.items():
            if n.endswith(k + "_joint"):
                nom[i] = v
    print("CMA_PORT dof order:", names[:6], "... nominal nonzero:", int((nom != 0).sum()), flush=True)
    k = float(os.environ.get("KP_SCALE", "1"))  # DIAGNOSTIC ONLY: scale Holosoma's PD gains in place
    if k != 1.0:
        base.p_gains.mul_(k)
        base.d_gains.mul_(math.sqrt(k))
        print("CMA_PORT diagnostic: kp x", k, "kd x", round(math.sqrt(k), 3), "-> leg kp now",
              [round(float(x), 1) for x in base.p_gains[:6]], flush=True)
    return idx, nom


def cma_act(agent, base, obs):
    if "s" not in _cache:
        _cache["s"] = _setup(base)
    ix, nom = _cache["s"]
    p = P
    n = base.num_envs
    t = base.episode_length_buf.float() * base.dt
    ramp = torch.clamp(t / 1.0, max=1.0)
    phi = 2 * math.pi * min(max(p["freq_hz"], 0.3), 3.0) * t
    g = get_projected_gravity(base)
    w = get_base_ang_vel(base)
    v = get_base_lin_vel(base)
    v_cmd = base.command_manager.commands[:, 0]
    fb_pitch = p["k_pitch"] * g[:, 0] + p["k_pitch_rate"] * w[:, 1] + p["k_vel"] * (v_cmd - v[:, 0])
    a = torch.zeros(n, len(nom), device=base.device)
    for side, ph in (("left", 0.0), ("right", math.pi)):
        s = torch.sin(phi + ph)
        a[:, ix[f"{side}_hip_pitch"]] = p["hip_offset"] + ramp * (-p["hip_amp"] * s) + fb_pitch
        a[:, ix[f"{side}_knee"]] = ramp * p["knee_amp"] * torch.clamp(torch.sin(phi + ph + p["knee_phase"]), min=0.0)
        a[:, ix[f"{side}_ankle_pitch"]] = ramp * p["ankle_amp"] * torch.sin(phi + ph + p["ankle_phase"])
        a[:, ix[f"{side}_hip_roll"]] = ramp * p["hip_roll_amp"] * torch.sin(phi) + p["k_roll"] * g[:, 1]
        a[:, ix[f"{side}_ankle_roll"]] = -p["k_ankle_roll"] * g[:, 1]
        a[:, ix[f"{side}_shoulder_pitch"]] = ramp * p["arm_swing"] * s
    a[:, ix["waist_pitch"]] = p["waist_pitch"]
    if os.environ.get("CMA_DEBUG"):
        st = base.simulator.robot_root_states
        k = int(base.episode_length_buf[0])
        if k % 5 == 0 and _cache.setdefault("dbg", 0) < 30:
            _cache["dbg"] += 1
            q = base.simulator.dof_pos[0]
            print(f"DBG k={k} z={float(st[0, 2]):.3f} g=({float(g[0, 0]):.2f},{float(g[0, 1]):.2f},{float(g[0, 2]):.2f}) "
                  f"vx={float(v[0, 0]):.2f} hipP={float(q[0]):.2f} knee={float(q[3]):.2f} ankP={float(q[4]):.2f} "
                  f"term={int(base.reset_buf[0])}", flush=True)
    mode = os.environ.get("CMA_MODE", "gait")  # sanity checks: hold a fixed pose instead of the gait
    if mode == "stand_default":
        return torch.zeros_like(a)  # Holosoma's own default pose
    if mode == "stand_cma":
        a.zero_()  # the harness nominal pose (what pd_stand does in the harness)
    target = nom + a
    return (target - base.default_dof_pos) / base.action_scales


fce.ACT = cma_act
fce.CONTROLLER = "cma:" + os.path.basename(THETA_FILE) + ":" + os.environ.get("CMA_MODE", "gait")
fce.main()
