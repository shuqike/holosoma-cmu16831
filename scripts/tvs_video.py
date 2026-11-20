"""Run tvs_eval_metrics.py with video recording working on the mjwarp backend.

Holosoma's WarpBackend.get_render_data calls mujoco_warp.get_data_into, which reads MjData.qM; MuJoCo 3.17 no
longer has that field, so recording crashes. For rendering only the pose is needed, so this copies qpos/qvel
(and mocap) of one world from the GPU and runs mj_kinematics. Physics and the policy are untouched.
Usage: python scripts/tvs_video.py <out.json> <eval_agent args...>
"""
import os
import runpy

import mujoco
import warp as wp

from holosoma.simulator.mujoco.backends.warp_backend import WarpBackend


def get_render_data(self, world_id: int = 0):
    world_id = max(0, min(world_id, self.num_envs - 1))
    with wp.ScopedDevice(self.mjw_device):
        wp.synchronize()
        d, r = self.mjw_data, self.render_data
        r.qpos[:] = d.qpos.numpy()[world_id]
        r.qvel[:] = d.qvel.numpy()[world_id]
        if self.model.nmocap:
            r.mocap_pos[:] = d.mocap_pos.numpy()[world_id]
            r.mocap_quat[:] = d.mocap_quat.numpy()[world_id]
    mujoco.mj_kinematics(self.model, r)
    return r


WarpBackend.get_render_data = get_render_data
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tvs_eval_metrics.py"), run_name="__main__")
