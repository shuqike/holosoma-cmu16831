"""Policies searched by CMA-ES in Holosoma (search.py, scripts/tvs_cma_search.py) and evaluated by scripts/tvs_cma_eval.py.

Each policy maps a parameter matrix P [envs, n_par] (one row per env) to Holosoma actions [envs, 29].

LinearPolicy: a = tanh(W @ normalise(obs) + b) * B on FastSAC's 100-dim actor observation (2,929 parameters).

GaitPolicy (24 parameters, structure and scales are design choices): joint targets = Holosoma's default pose + offsets,
built like the CPU-harness gait (scripts/tvs_harness/controllers.py) but with the feedback this environment needs:
  * stepping follows Holosoma's own gait clock (the left/right phases that also drive the reward's feet_phase term and
    stop when the command is zero), so a sine of each leg's phase drives hip pitch, knee (half-wave) and ankle pitch
  * balance feedback from projected gravity (lean) and body angular velocity: sagittal to hip pitch AND ankle pitch,
    lateral to hip roll AND ankle roll (the harness gait had no ankle-pitch feedback and fell here within ~1 s)
  * command terms: vx, vy, yaw-rate feed-forward plus vx/vy velocity-error feedback
  * constant hip/knee/ankle offsets, waist pitch, arm swing
Parameter theta = 0 holds Holosoma's default pose; theta = 1 gives the scale listed in GAIT_PARAMS (rad, rad/(unit g),
rad/(rad/s) or rad/(m/s)). Targets are converted to actions exactly: action = offset / action_scale.
"""
import math

import torch

from holosoma.managers.observation.terms.locomotion import get_base_ang_vel, get_base_lin_vel, get_projected_gravity

GAIT_PARAMS = [  # name, scale (value at theta = 1)
    ("hip_amp", 0.3), ("hip_phase", math.pi),
    ("knee_amp", 0.4), ("knee_phase", math.pi),
    ("ankle_amp", 0.2), ("ankle_phase", math.pi),
    ("hip_off", 0.2), ("knee_off", 0.2), ("ankle_off", 0.2),
    ("hip_g_pitch", 1.0), ("hip_w_pitch", 0.2),        # lean / pitch rate -> hip pitch
    ("ank_g_pitch", 1.0), ("ank_w_pitch", 0.2),        # lean / pitch rate -> ankle pitch
    ("hip_g_roll", 1.0), ("hip_w_roll", 0.2),          # side lean / roll rate -> hip roll
    ("ank_g_roll", 1.0), ("ank_w_roll", 0.2),          # side lean / roll rate -> ankle roll
    ("vx_ff", 0.5), ("vx_err", 0.5),                   # forward command / speed error -> hip pitch
    ("vy_ff", 0.5), ("vy_err", 0.5),                   # sideways command / error -> hip roll
    ("yaw_ff", 0.5),                                   # yaw-rate command -> hip yaw
    ("waist_pitch", 0.2), ("arm_swing", 0.4),
]


class LinearPolicy:
    name = "linear"

    def __init__(self, n_obs, bound):
        self.n_obs, self.n_act, self.bound = n_obs, bound.shape[0], bound
        self.n_par = self.n_act * n_obs + self.n_act
        self.uses_norm = True

    def act(self, P, obs, base, mean, std):
        W = P[:, : self.n_act * self.n_obs].view(-1, self.n_act, self.n_obs)
        b = P[:, self.n_act * self.n_obs:]
        x = ((obs - mean) / std).clamp(-5, 5)
        return torch.tanh(torch.bmm(W, x[:, :, None]).squeeze(2) + b) * self.bound


class GaitPolicy:
    name = "gait"

    def __init__(self, base, bound):
        self.bound = bound
        self.n_par = len(GAIT_PARAMS)
        self.uses_norm = False
        self.scale = torch.tensor([s for _, s in GAIT_PARAMS], device=base.device)
        self.k = {n: i for i, (n, _) in enumerate(GAIT_PARAMS)}
        names = list(base.dof_names)
        self.ix = {n.replace("_joint", ""): i for i, n in enumerate(names)}
        self.n_act = len(names)

    def act(self, P, obs, base, mean=None, std=None):
        p = P * self.scale
        c = lambda n: p[:, self.k[n]]  # noqa: E731
        dev = base.device
        phase = base.command_manager.get_state("locomotion_gait").phase[: P.shape[0]]   # [envs, 2] left, right
        cmd = base.command_manager.commands[: P.shape[0], :3]
        g = get_projected_gravity(base)[: P.shape[0]]
        w = get_base_ang_vel(base)[: P.shape[0]]
        v = get_base_lin_vel(base)[: P.shape[0]]
        walking = (cmd[:, :2].norm(dim=1) > 0.01) | (cmd[:, 2].abs() > 0.01)
        hip_pitch_fb = (c("hip_g_pitch") * g[:, 0] + c("hip_w_pitch") * w[:, 1]
                        + c("vx_ff") * cmd[:, 0] + c("vx_err") * (cmd[:, 0] - v[:, 0]))
        ank_pitch_fb = c("ank_g_pitch") * g[:, 0] + c("ank_w_pitch") * w[:, 1]
        hip_roll_fb = (c("hip_g_roll") * g[:, 1] + c("hip_w_roll") * w[:, 0]
                       + c("vy_ff") * cmd[:, 1] + c("vy_err") * (cmd[:, 1] - v[:, 1]))
        ank_roll_fb = c("ank_g_roll") * g[:, 1] + c("ank_w_roll") * w[:, 0]
        off = torch.zeros(P.shape[0], self.n_act, device=dev)
        wk = walking.float()
        for j, side in enumerate(("left", "right")):
            ph = phase[:, j]
            off[:, self.ix[f"{side}_hip_pitch"]] = c("hip_off") + wk * c("hip_amp") * torch.sin(ph + c("hip_phase")) + hip_pitch_fb
            off[:, self.ix[f"{side}_knee"]] = c("knee_off") + wk * c("knee_amp") * torch.clamp(torch.sin(ph + c("knee_phase")), min=0)
            off[:, self.ix[f"{side}_ankle_pitch"]] = c("ankle_off") + wk * c("ankle_amp") * torch.sin(ph + c("ankle_phase")) + ank_pitch_fb
            off[:, self.ix[f"{side}_hip_roll"]] = hip_roll_fb
            off[:, self.ix[f"{side}_ankle_roll"]] = ank_roll_fb
            off[:, self.ix[f"{side}_hip_yaw"]] = c("yaw_ff") * cmd[:, 2]
            off[:, self.ix[f"{side}_shoulder_pitch"]] = wk * c("arm_swing") * torch.sin(ph)
        off[:, self.ix["waist_pitch"]] = c("waist_pitch")
        act = off / base.action_scales
        return torch.maximum(torch.minimum(act, self.bound), -self.bound)   # same action bounds as FastSAC


def make_policy(name, base, n_obs, bound):
    return LinearPolicy(n_obs, bound) if name == "linear" else GaitPolicy(base, bound)
