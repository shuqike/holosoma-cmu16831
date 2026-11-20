"""Shape and limit checks of the CMA-ES policies with a stand-in for the Holosoma env (no simulator needed)."""

from types import SimpleNamespace

import torch

from holosoma.agents.cma_es import policies
from holosoma.agents.cma_es.policies import GAIT_PARAMS, GaitPolicy, LinearPolicy

G1_DOFS = [
    f"{s}_{j}_joint" for s in ("left", "right")
    for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
] + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"] + [
    f"{s}_{j}_joint" for s in ("left", "right")
    for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
]


def _fake_base(n, monkeypatch, cmd=(0.5, 0.0, 0.0)):
    state = SimpleNamespace(phase=torch.rand(n, 2) * 6.28)
    base = SimpleNamespace(
        device="cpu",
        dof_names=G1_DOFS,
        action_scales=torch.full((29,), 0.25),
        command_manager=SimpleNamespace(
            commands=torch.tensor(cmd).repeat(n, 1), get_state=lambda name: state),
    )
    monkeypatch.setattr(policies, "get_projected_gravity", lambda b: torch.randn(n, 3) * 0.1)
    monkeypatch.setattr(policies, "get_base_ang_vel", lambda b: torch.randn(n, 3) * 0.1)
    monkeypatch.setattr(policies, "get_base_lin_vel", lambda b: torch.randn(n, 3) * 0.1)
    return base


def test_linear_policy_shape_and_bound():
    n_obs, n, bound = 100, 8, torch.full((29,), 2.0)
    pol = LinearPolicy(n_obs, bound)
    assert pol.n_par == 29 * 100 + 29
    P = torch.randn(n, pol.n_par) * 10
    a = pol.act(P, torch.randn(n, n_obs), None, torch.zeros(n_obs), torch.ones(n_obs))
    assert a.shape == (n, 29)
    assert torch.all(a.abs() <= bound)
    assert torch.all(pol.act(torch.zeros(n, pol.n_par), torch.randn(n, n_obs), None,
                             torch.zeros(n_obs), torch.ones(n_obs)) == 0)


def test_gait_policy_zero_params_hold_default_pose(monkeypatch):
    n = 6
    base = _fake_base(n, monkeypatch)
    pol = GaitPolicy(base, torch.full((29,), 10.0))
    assert pol.n_par == len(GAIT_PARAMS) == 24
    a = pol.act(torch.zeros(n, pol.n_par), torch.zeros(n, 100), base)
    assert a.shape == (n, 29)
    assert torch.all(a == 0)


def test_gait_policy_offset_and_bound(monkeypatch):
    n = 4
    base = _fake_base(n, monkeypatch, cmd=(0.0, 0.0, 0.0))  # zero command: no stepping
    pol = GaitPolicy(base, torch.full((29,), 0.5))
    P = torch.zeros(n, pol.n_par)
    P[:, pol.k["knee_off"]] = 0.5  # 0.1 rad -> action 0.4
    a = pol.act(P, torch.zeros(n, 100), base)
    knee = G1_DOFS.index("left_knee_joint")
    assert torch.allclose(a[:, knee], torch.full((n,), 0.4))
    P[:, pol.k["knee_off"]] = 100.0
    assert torch.all(pol.act(P, torch.zeros(n, 100), base).abs() <= 0.5)
