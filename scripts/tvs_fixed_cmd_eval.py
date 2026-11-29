"""Fixed-command evaluation of a Holosoma FastSAC checkpoint (runs locally in WSL).

Same loader and env as tvs_eval_metrics.py, but every env gets one FIXED velocity command for the whole
episode instead of Holosoma's random commands (resampled every 10 s during training). Envs are split
evenly over the commands in COMMANDS (env i -> command i % len(COMMANDS)), so one run covers all of them.
Only the evaluation commands change; the policy, physics, terrain and push settings come from the CLI.

Per command group, over one 20 s episode (1000 policy steps at 50 Hz):
  fall_rate       = share of envs that terminated before the 20 s time-out
  survival_s      = mean time to first termination (20 if none)
  lin_vel_err     = median over envs of mean |v_xy(body) - cmd_xy| (m/s), while alive, after the first 2 s
  yaw_err         = median over envs of mean |w_z - cmd_wz| (rad/s), same window
  vx, vy, wz      = mean achieved body velocities, same window (to see what the robot actually does)
The first 2 s are skipped for velocity metrics because every episode starts from standing.

Usage: python scripts/tvs_fixed_cmd_eval.py <out.json> --checkpoint=... [eval_agent args]   (or tvs_fixed_cmd_eval.sh)
Other controllers (tvs_cma_eval.py, tvs_harness_gait_port.py) import this module and replace ACT, then call main().
"""
import json
import sys
import time

import torch

OUT = None

from holosoma.agents.fast_sac.fast_sac_agent import FastSACAgent  # noqa: E402
from holosoma.managers.command.terms.locomotion import LocomotionCommand  # noqa: E402
from holosoma.managers.observation.terms.locomotion import get_base_ang_vel, get_base_lin_vel  # noqa: E402
import holosoma.eval_agent as ea  # noqa: E402

# name: (vx m/s, vy m/s, wz rad/s). All inside the training ranges (each in [-1, 1]).
# 0.3 m/s forward ~ the CMA-ES v5 speed (0.32 m/s); 0.6 m/s ~ mean commanded speed under random commands.
COMMANDS = {
    "stand": (0.0, 0.0, 0.0),
    "fwd_0.3": (0.3, 0.0, 0.0),
    "fwd_0.6": (0.6, 0.0, 0.0),
    "fwd_1.0": (1.0, 0.0, 0.0),
    "back_0.3": (-0.3, 0.0, 0.0),
    "side_0.3": (0.0, 0.3, 0.0),
    "turn_0.5": (0.0, 0.0, 0.5),
    "fwd_0.5_turn_0.5": (0.5, 0.0, 0.5),
}
NAMES = list(COMMANDS)
SKIP = 100  # policy steps (2 s) excluded from velocity metrics
_FIXED = {}


def _fixed_for(env):
    key = (env.num_envs, str(env.device))
    if key not in _FIXED:
        table = torch.tensor([COMMANDS[n] for n in NAMES], dtype=torch.float32, device=env.device)
        group = torch.arange(env.num_envs, device=env.device) % len(NAMES)
        _FIXED[key] = (table[group], group)
    return _FIXED[key]


def _resample(self, env_ids):
    """Replacement for LocomotionCommand._resample: write the env's fixed command, keep gait handling."""
    if self.commands is None or env_ids.numel() == 0:
        return
    cmd, _ = _fixed_for(self.env)
    self.commands[env_ids, :3] = cmd[env_ids]
    manager = getattr(self, "manager", None)
    gait_state = manager.get_state("locomotion_gait") if manager is not None else None
    if gait_state is not None:
        gait_state.resample_frequency(env_ids)


def fastsac_act(agent, base, obs):
    """Default controller: the loaded FastSAC actor."""
    nobs = agent.obs_normalizer(obs, update=False) if agent.obs_normalization else obs
    return agent.actor(nobs)[0]


ACT = fastsac_act
CONTROLLER = "fastsac"


def evaluate_policy(self, max_eval_steps=None):
    base = self.env._env
    n, dev = base.num_envs, base.device
    steps = max_eval_steps or 1000
    obs = self.env.reset()
    cmd_fixed, group = _fixed_for(base)
    act = ACT
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    surv = torch.zeros(n, device=dev)
    cnt = torch.zeros(n, device=dev)
    lin_err = torch.zeros(n, device=dev); yaw_err = torch.zeros(n, device=dev)
    vel_sum = torch.zeros(n, 3, device=dev)
    forward_velocity_sum = torch.zeros(n, device=dev)
    horizon_error_sum = torch.zeros_like(forward_velocity_sum)
    max_cmd_dev = 0.0
    t0 = time.perf_counter()
    with torch.no_grad():
        for k in range(steps):
            cmd = base.command_manager.commands[:, :3].clone()
            max_cmd_dev = max(max_cmd_dev, float((cmd - cmd_fixed).abs().max()))
            # Sample before stepping to avoid counting the post-fall reset state.
            # Zero progress after a fall defines the common fixed-horizon denominator.
            forward_v = torch.where(alive, get_base_lin_vel(base)[:, 0], 0.)
            forward_velocity_sum += forward_v
            horizon_error_sum += (forward_v - cmd[:, 0]).abs()
            obs, _, _, _ = self.env.step(act(self, base, obs))
            v = get_base_lin_vel(base)[:, :2]; w = get_base_ang_vel(base)[:, 2]
            a = alive.float()
            surv += a
            if k >= SKIP:
                lin_err += a * (v - cmd[:, :2]).norm(dim=1)
                yaw_err += a * (w - cmd[:, 2]).abs()
                vel_sum += a[:, None] * torch.cat([v, w[:, None]], 1)
                cnt += a
            alive &= ~(base.reset_buf.bool() & ~base.time_out_buf.bool())
    dt = float(getattr(base, "dt", 0.02))
    c = cnt.clamp(min=1)
    res = {"controller": CONTROLLER, "n_envs": n, "steps": steps, "policy_dt": dt,
           "eval_wall_s": time.perf_counter() - t0,
           "max_command_deviation": max_cmd_dev, "groups": {}}
    for gi, name in enumerate(NAMES):
        m = group == gi
        has = m & (cnt > 0)  # envs that survived past the 2 s window
        vel = (vel_sum[has] / c[has, None]).mean(0) if has.any() else torch.full((3,), float("nan"))
        res["groups"][name] = {
            "command": COMMANDS[name], "n": int(m.sum()),
            "body_forward_travel_m_mean": float(forward_velocity_sum[m].mean() * dt),
            "horizon_forward_mae_mps": float(horizon_error_sum[m].mean() / steps),
            "fall_rate": float((~alive[m]).float().mean()),
            "survival_s_mean": float((surv[m] * dt).mean()),
            "lin_vel_err_mps_median": float((lin_err[has] / c[has]).median()) if has.any() else float("nan"),
            "yaw_err_radps_median": float((yaw_err[has] / c[has]).median()) if has.any() else float("nan"),
            "vx_mean": float(vel[0]), "vy_mean": float(vel[1]), "wz_mean": float(vel[2]),
        }
    print("EVAL_RESULT", json.dumps(res), flush=True)
    json.dump(res, open(OUT, "w"), indent=1)


def main():
    global OUT
    OUT = sys.argv.pop(1)
    LocomotionCommand._resample = _resample
    FastSACAgent.evaluate_policy = evaluate_policy
    ea.main()


if __name__ == "__main__":
    main()
