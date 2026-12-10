"""Controlled transfer environment with measurements taken before automatic reset.

The subclass is used only by scripts/sim2sim/worker.py. It does not alter the
training environment, actor, or simulator implementation. Observation/reward
frame conversions are confined to evaluation-only hooks.
"""
from __future__ import annotations

import math

from holosoma.evaluation.metrics import episode_metrics
from holosoma.evaluation.frames import native_to_world, world_to_native
from holosoma.evaluation.signals import inverse_rotate, physical_base_ang_vel
from holosoma.utils.rotations import quat_apply
from holosoma.envs.locomotion.locomotion_manager import LeggedRobotLocomotionManager
from holosoma.managers.observation.terms.locomotion import (
    get_base_lin_vel, get_projected_gravity,
)
from holosoma.utils.safe_torch_import import torch


class ControlledTransferEnv(LeggedRobotLocomotionManager):
    def __init__(self, config, *, device, protocol):
        self.protocol = protocol
        self.target_simulator = "isaacgym" if config.simulator.config.name == "isaacgym" else "mjwarp"
        self.collecting = False
        self.trials = None
        self.telemetry = []
        super().__init__(config, device=device)
        self.set_is_evaluating()
        expected_dt = protocol["physics_dt"] * protocol["control_decimation"]
        if not math.isclose(self.dt, expected_dt, abs_tol=1e-9):
            raise ValueError("Runtime control period differs from the protocol")
        if list(self.dof_names) != list(config.robot.dof_names):
            raise ValueError("Simulator joint ordering differs from the saved actor interface")

    def _reset_dofs(self, env_ids, target_state=None):
        if self.trials is None:
            self.simulator.dof_pos[env_ids] = self.default_dof_pos[env_ids]
        else:
            self.simulator.dof_pos[env_ids] = self.initial_joint_positions[env_ids]
        self.simulator.dof_vel[env_ids] = 0.0

    def _reset_root_states(self, env_ids, target_root_states=None):
        states = self.base_init_state.repeat(len(env_ids), 1)
        if self.trials is not None:
            states[:, 3:7] = self.initial_quaternions[env_ids]
            states[:, 7:10] = self.initial_linear_velocity[env_ids]
            states[:, 10:13] = world_to_native(
                self.initial_angular_velocity[env_ids], self.initial_quaternions[env_ids],
                self.target_simulator, inverse_rotate,
            )
        else:
            states[:, 7:13] = 0.0
        states[:, :3] += self.terrain_manager.get_state("locomotion_terrain").env_origins[env_ids]
        self.simulator.robot_root_states[env_ids] = states

    def begin_case(self, case, trials, requested_ids):
        """Reset directly, without reset_all()'s unmeasured zero-action step."""
        self.collecting = False
        self.trials = trials
        self.case = case
        self.telemetry = []
        self.records = {}
        n = self.num_envs
        if len(trials) != n or any(t["trial_id"] != i for i, t in enumerate(trials)):
            raise ValueError("Each trial must retain its fixed simulator slot")
        tensor = lambda values: torch.tensor(values, dtype=torch.float32, device=self.device)
        self.initial_joint_positions = self.default_dof_pos + tensor([
            [t["joint_offsets"][name] for name in self.dof_names] for t in trials
        ])
        rpy = tensor([t["rpy"] for t in trials])
        cr, cp, cy = torch.cos(rpy / 2).unbind(1)
        sr, sp, sy = torch.sin(rpy / 2).unbind(1)
        self.initial_quaternions = torch.stack((
            sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy,
            cr*cp*sy-sr*sp*cy, cr*cp*cy+sr*sp*sy,
        ), dim=1)  # xyzw, matching Holosoma's simulator interface
        self.initial_linear_velocity = tensor([t["linear_velocity"] for t in trials])
        self.initial_angular_velocity = tensor([t["angular_velocity"] for t in trials])
        ids = torch.arange(n, device=self.device)
        self.reset_envs_idx(ids)
        self.command_manager.commands[:] = tensor(case["command"])
        gait = self.command_manager.get_state("locomotion_gait")
        phases = tensor([t["gait_phase"] for t in trials])
        gait.phase_offset[:, 0] = phases
        gait.phase_offset[:, 1] = torch.remainder(phases + math.pi + math.pi, 2*math.pi) - math.pi
        gait.phase[:] = gait.phase_offset
        self._refresh_envs_after_reset(ids)
        # Check the realized state, not just the values requested from the backend.
        actual = self.simulator.robot_root_states
        origins = self.terrain_manager.get_state("locomotion_terrain").env_origins
        errors = {
            "joint_position": float((self.simulator.dof_pos - self.initial_joint_positions).abs().max()),
            "joint_velocity": float(self.simulator.dof_vel.abs().max()),
            "root_position": float((actual[:, :3] - origins - self.base_init_state[:3]).abs().max()),
            "root_linear_velocity": float((actual[:, 7:10] - self.initial_linear_velocity).abs().max()),
            "root_angular_velocity_world": float((native_to_world(
                actual[:, 10:13], actual[:, 3:7], self.target_simulator,
                lambda q, v: quat_apply(q, v, w_last=True),
            ) - self.initial_angular_velocity).abs().max()),
            "root_orientation": float((1 - (actual[:, 3:7] * self.initial_quaternions).sum(1).abs()).abs().max()),
        }
        if any(error > 1e-5 for error in errors.values()):
            raise ValueError("Simulator did not realize the prescribed initial state: " + str(errors))
        self.initial_state_audit = errors
        self.episode_length_buf.zero_()
        self.reset_buf.zero_()
        self.time_out_buf.zero_()
        self._compute_observations()
        self._clip_observations()
        self.active = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.active[list(requested_ids)] = True
        self.counts = torch.zeros(n, dtype=torch.long, device=self.device)
        self.sums = torch.zeros(n, 5, dtype=torch.float64, device=self.device)
        self.fallen = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.tilt = torch.zeros(n, device=self.device)
        self.height = torch.zeros(n, device=self.device)
        self.collecting = True
        return self.obs_buf_dict

    def _check_termination(self):
        self.height = self.simulator.robot_root_states[:, 2] - self.terrain_manager.get_state(
            "locomotion_terrain"
        ).env_origins[:, 2]
        gravity = get_projected_gravity(self)
        self.tilt = torch.acos(torch.clamp(-gravity[:, 2], -1, 1))
        self.fallen = (self.height < self.protocol["minimum_height_m"]) | (
            self.tilt > math.radians(self.protocol["maximum_tilt_deg"])
        )
        horizon = round(self.protocol["episode_seconds"] / self.dt)
        self.time_out_buf[:] = (self.episode_length_buf >= horizon) & ~self.fallen
        self.reset_buf[:] = (self.fallen | self.time_out_buf).long()

    def _update_log_dict(self):
        """BaseTask calls this after reward computation and before any resets."""
        if not self.collecting:
            return
        linear = get_base_lin_vel(self)
        angular = physical_base_ang_vel(self)
        # MuJoCo root states are an indexable proxy, not a torch.Tensor.
        for values in (self.simulator.robot_root_states[:], self.simulator.dof_state[:], linear, angular, self.rew_buf):
            if not torch.isfinite(values).all():
                raise FloatingPointError("Nonfinite simulation state/reward; this is a failed job, not a fall")
        command = self.command_manager.commands
        expected = torch.tensor(self.case["command"], device=self.device)
        if not torch.allclose(command[self.active], expected.expand_as(command[self.active]), atol=1e-7):
            raise ValueError("Command changed during an active evaluation episode")
        error_xy = ((linear[:, :2] - command[:, :2]) ** 2).sum(1)
        error_yaw = (angular[:, 2] - command[:, 2]) ** 2
        increments = torch.stack((
            error_xy, error_yaw,
            torch.exp(-error_xy / self.protocol["tracking_sigma"]),
            torch.exp(-error_yaw / self.protocol["tracking_sigma"]), self.rew_buf,
        ), dim=1).double()
        self.sums[self.active] += increments[self.active]
        self.counts[self.active] += 1
        finished = self.active & (self.reset_buf != 0)
        interval = self.protocol["telemetry_interval_steps"]
        sampled = self.active & ((self.counts % interval == 0) | finished | (self.counts == 1))
        for index in sampled.nonzero(as_tuple=False).flatten().tolist():
            self.telemetry.append({
                "case": self.case["name"], "trial_id": index, "step": int(self.counts[index]),
                "time_s": float(self.counts[index]) * self.dt,
                "vx": float(linear[index, 0]), "vy": float(linear[index, 1]),
                "yaw_rate": float(angular[index, 2]), "height_m": float(self.height[index]),
                "tilt_deg": math.degrees(float(self.tilt[index])),
                "fall": bool(self.fallen[index]), "timeout": bool(self.time_out_buf[index]),
            })
        for index in finished.nonzero(as_tuple=False).flatten().tolist():
            steps = int(self.counts[index])
            sums = self.sums[index].cpu().tolist()
            self.records[index] = episode_metrics(
                self.case["name"], index, steps, self.dt,
                self.protocol["episode_seconds"], bool(self.fallen[index]), sums,
            )
        self.active[finished] = False
