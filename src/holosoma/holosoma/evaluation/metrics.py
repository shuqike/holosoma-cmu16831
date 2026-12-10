"""Simulator-independent definitions of the frozen-policy episode metrics."""
from __future__ import annotations

import math


def episode_metrics(case, trial_id, steps, dt, horizon_s, fallen, sums):
    """sums: planar error², yaw error², linear score, yaw score, dt-scaled reward."""
    if steps <= 0 or len(sums) != 5 or not all(math.isfinite(v) for v in sums):
        raise ValueError("Invalid episode accumulators")
    return {
        "case": case, "trial_id": trial_id, "steps": steps, "duration_s": steps * dt,
        "end_reason": "fall" if fallen else "timeout", "fall_fraction": int(fallen),
        "planar_velocity_rmse_mps": math.sqrt(sums[0] / steps),
        "yaw_velocity_rmse_radps": math.sqrt(sums[1] / steps),
        "linear_tracking_score": sums[2] * dt / horizon_s,
        "yaw_tracking_score": sums[3] * dt / horizon_s,
        "episode_return": sums[4],
    }
