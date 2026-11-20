"""Frozen first-episode evaluation of a checkpoint on MuJoCo Warp, same protocol as
scripts/evaluate_g1_checkpoint.py (experiment/supermimic branch), so numbers are comparable across branches.

Protocol (copied from that script; only the simulator loader differs):
  * the task is the checkpoint's own saved training config (holosoma.eval_agent loads holosoma_config.yaml); the
    evaluation-only overrides of eval_agent are undone on the command line (tvs_frozen_eval.sh passes 20 s episodes and
    random spawn, as in training). Random commands, observation noise, domain randomization and pushes stay ON.
  * frozen policy: weights and observation normalization only, normalizer not updated, deterministic action
    (FastSAC: tanh(mean) via get_inference_policy; CMA-ES: the search mean), no exploration noise
  * training curriculum state is NOT imported (the checkpoint's env_state, i.e. reward penalty scale and episode
    tracker, is skipped), so every method is scored in the same fresh evaluation distribution
  * seed 31415 for setup, reseeded to seed + 1 right before reset (as in evaluate_g1_checkpoint.py); 512 envs
  * exactly one complete first episode per env (ceil(20 s / dt) + 2 steps); censored episodes are an error
Metrics (mean and standard error over envs, same names as evaluate_g1_checkpoint.py): episode_return, discounted_episode_return
(gamma from the algo config), episode_seconds, timeout_fraction, linear/angular_velocity_episode_score (Holosoma's
tracking reward terms summed over the episode / 20 s), action_rate_episode_penalty, episode_planar_velocity_rmse_mps,
episode_yaw_velocity_rmse_radps; plus fall_fraction = 1 - timeout_fraction.

Usage: python scripts/tvs_frozen_eval.py <out_dir> [--cma-state=<cma_state.json>] --checkpoint=<fastsac ckpt>
           --training.seed=31415 --training.num-envs=512 [eval_agent args]          (or scripts/tvs_frozen_eval.sh)
With --cma-state the FastSAC checkpoint only provides the task config; the CMA-ES mean parameters are evaluated.
"""
import hashlib
import json
import math
import os
import sys

OUT = sys.argv.pop(1)
CMA_STATE = None
for a in list(sys.argv):
    if a.startswith("--cma-state="):
        CMA_STATE = a.split("=", 1)[1]
        sys.argv.remove(a)
CKPT = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--checkpoint=")), None)
SEED = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--training.seed=")), "31415"))
os.makedirs(OUT, exist_ok=False)

import torch  # noqa: E402

from holosoma.agents.fast_sac.fast_sac_agent import FastSACAgent  # noqa: E402
from holosoma.managers.observation.terms.locomotion import get_base_ang_vel, get_base_lin_vel  # noqa: E402
from holosoma.managers.reward.terms.locomotion import tracking_ang_vel, tracking_lin_vel  # noqa: E402
from holosoma.utils.common import seeding  # noqa: E402
import holosoma.eval_agent as ea  # noqa: E402


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def short_path(path):
    """Machine-independent name for a result file: '<parent dir>/<file>' (the sha256 identifies the exact file)."""
    p = os.path.abspath(path)
    return os.path.join(os.path.basename(os.path.dirname(p)), os.path.basename(p))


def cma_policy(env):
    from holosoma.agents.cma_es.policies import make_policy
    st = json.load(open(CMA_STATE))
    dev = env.device
    bound = torch.tensor(st["action_bound"], device=dev)
    pol = make_policy(st.get("policy", "linear"), env, st["n_obs"], bound)
    p = torch.tensor(st["mean_params"], device=dev)
    mean = torch.tensor(st["obs_mean"], device=dev)
    std = torch.tensor(st["obs_std"], device=dev)

    def policy_fn(obs):
        x = obs["actor_obs"]
        return pol.act(p.expand(x.shape[0], -1), x, env, mean, std)
    return policy_fn, {"cma_state": short_path(CMA_STATE), "cma_state_sha256": sha256(CMA_STATE), "cma_policy": st.get("policy", "linear"),
                       "cma_generation": st["gen"], "cma_wall_s": st.get("wall_s")}  # older states: no "policy" key = linear


def evaluate_policy(self, max_eval_steps=None):
    env = self.env._env
    gamma = float(self.config.gamma)
    if CMA_STATE:
        policy, extra = cma_policy(env)
        algorithm = f"cma_es_{extra['cma_policy']}"
    else:
        policy, extra = self.get_inference_policy(), {}
        algorithm = "fastsac"
    num_envs = env.num_envs
    max_seconds = float(env.max_episode_length_s) if hasattr(env, "max_episode_length_s") else 20.0
    report = dict(algorithm=algorithm, simulator="mjwarp", checkpoint=short_path(CKPT), checkpoint_sha256=sha256(CKPT),
                  seed=SEED, num_envs=num_envs, protocol="frozen first episode (evaluate_g1_checkpoint.py protocol)",
                  curriculum_from_checkpoint=False, **extra)
    if not CMA_STATE:
        ck = torch.load(CKPT, map_location="cpu", weights_only=False)
        report["training_transitions"] = (int(ck["global_step"]) + 1) * 4096
    seeding(SEED + 1, torch_deterministic=False)  # isolate reset RNG from agent setup, as in evaluate_g1_checkpoint.py
    obs = env.reset_all()
    report["initial_penalty_scale"] = float(getattr(env, "reward_penalty_scale", float("nan")))
    metrics = {}
    compute_reward = env._compute_reward
    lin_params = env.reward_manager.get_term_cfg("tracking_lin_vel").params
    ang_params = env.reward_manager.get_term_cfg("tracking_ang_vel").params

    def record_reward():
        compute_reward()
        metrics["linear_score"] = tracking_lin_vel(env, **lin_params).clone()
        metrics["angular_score"] = tracking_ang_vel(env, **ang_params).clone()
        metrics["linear_squared_error"] = (env.command_manager.commands[:, :2] - get_base_lin_vel(env)[:, :2]).square().sum(-1)
        metrics["yaw_squared_error"] = (env.command_manager.commands[:, 2] - get_base_ang_vel(env)[:, 2]).square()
        metrics["action_rate"] = (env.action_manager.action - env.action_manager.prev_action).square().sum(-1)
    env._compute_reward = record_reward
    dev = env.device
    active = torch.ones(num_envs, dtype=torch.bool, device=dev)
    length = torch.zeros(num_envs, device=dev)
    episode_return = torch.zeros_like(length)
    discounted_return = torch.zeros_like(length)
    totals = {k: length.clone() for k in ("linear_score", "angular_score", "linear_squared_error",
                                          "yaw_squared_error", "action_rate")}
    timeouts = torch.zeros_like(active)
    steps = math.ceil(max_seconds / env.dt) + 2
    with torch.no_grad():
        for step in range(steps):
            obs, reward, done, info = env.step({"actions": policy(obs)})
            length += active
            episode_return += reward * active
            discounted_return += (gamma ** step) * reward * active
            for k in totals:
                totals[k] += metrics[k] * active
            finished = active & done.bool()
            timeouts |= finished & info["time_outs"].bool()
            active &= ~done.bool()
            if not active.any():
                break
    assert not active.any(), "Some first episodes were censored by the evaluation boundary"

    def mean_se(v):
        return dict(mean=v.mean().item(), standard_error=(v.std() / math.sqrt(num_envs)).item())
    report.update(
        completed_episodes=int((~active).sum()), censored_episodes=int(active.sum()),
        simulated_control_steps=step + 1, evaluation_simulator_transitions=(step + 1) * num_envs,
        final_penalty_scale=float(getattr(env, "reward_penalty_scale", float("nan"))),
        max_episode_seconds=max_seconds, gamma=gamma,
        timeout_fraction=timeouts.float().mean().item(),
        fall_fraction=1.0 - timeouts.float().mean().item(),
        episode_return=mean_se(episode_return),
        discounted_episode_return=mean_se(discounted_return),
        episode_seconds=mean_se(length * env.dt),
        linear_velocity_episode_score=mean_se(totals["linear_score"] / max_seconds),
        angular_velocity_episode_score=mean_se(totals["angular_score"] / max_seconds),
        action_rate_episode_penalty=mean_se(totals["action_rate"] / max_seconds),
        episode_planar_velocity_rmse_mps=mean_se((totals["linear_squared_error"] / length).sqrt()),
        episode_yaw_velocity_rmse_radps=mean_se((totals["yaw_squared_error"] / length).sqrt()))
    torch.save({"length": length.cpu(), "timeouts": timeouts.cpu(), "episode_return": episode_return.cpu(),
                "discounted_return": discounted_return.cpu(), **{k: v.cpu() for k, v in totals.items()}},
               os.path.join(OUT, "episodes.pt"))
    with open(os.path.join(OUT, "evaluation.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("FROZEN_EVAL " + json.dumps({k: report[k] for k in ("algorithm", "fall_fraction", "episode_seconds",
                                                               "episode_planar_velocity_rmse_mps")}), flush=True)


FastSACAgent.evaluate_policy = evaluate_policy
FastSACAgent._restore_env_state = lambda self, env_state: None  # do not import the training curriculum state
ea.main()
