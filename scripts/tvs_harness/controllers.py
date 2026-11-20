"""Stand-in controllers implementing the shared interface: reset(env), act(obs) -> 29 joint offsets."""
import numpy as np


class PDStand:
    """Hold the nominal bent-knee pose (zero offset). Sanity check: should stand, not walk."""
    name = "pd_stand"

    def reset(self, env):
        self.nu = env.m.nu

    def act(self, obs):
        return np.zeros(self.nu)


class RandomOffsets:
    """Uniform random joint offsets each step. Sanity check: should fall."""
    name = "random"

    def __init__(self, scale=0.5, seed=0):
        self.scale, self.rng = scale, np.random.default_rng(seed)

    def reset(self, env):
        self.nu = env.m.nu

    def act(self, obs):
        return self.rng.uniform(-self.scale, self.scale, self.nu)


# Parameterised gait: open-loop oscillator + 4 simple balance feedback gains.
# The structure is a design choice (not from the literature); values come from black-box optimisation (CMA-ES).
GAIT_PARAMS = [
    # name,            scale (theta=1 -> value), offset
    ("freq_hz",        0.5,  1.4),   # stride frequency
    ("hip_amp",        0.3,  0.0),
    ("knee_amp",       0.4,  0.3),
    ("knee_phase",     1.5,  0.0),
    ("ankle_amp",      0.2,  0.0),
    ("ankle_phase",    1.5,  0.0),
    ("hip_offset",     0.2,  0.0),
    ("hip_roll_amp",   0.1,  0.0),
    ("k_pitch",        1.0,  0.0),   # forward lean -> hip pitch
    ("k_pitch_rate",   0.2,  0.0),
    ("k_roll",         1.0,  0.0),   # lateral lean -> hip roll
    ("k_ankle_roll",   1.0,  0.0),   # lateral lean -> ankle roll
    ("k_vel",          0.5,  0.0),   # speed error -> hip pitch offset
    ("waist_pitch",    0.2,  0.0),
    ("arm_swing",      0.4,  0.0),
]
N_GAIT = len(GAIT_PARAMS)


class ParamGait:
    name = "cma_gait"

    def __init__(self, theta):
        th = np.asarray(theta, float)
        self.p = {n: o + s * th[i] for i, (n, s, o) in enumerate(GAIT_PARAMS)}

    def reset(self, env):
        self.nu = env.m.nu
        self.ix = env.idx

    def act(self, obs):
        p, ix = self.p, self.ix
        t = obs["t"]
        ramp = min(1.0, t / 1.0)
        phi = 2 * np.pi * np.clip(p["freq_hz"], 0.3, 3.0) * t
        g = obs["gravity_body"]
        fb_pitch = (p["k_pitch"] * g[0] + p["k_pitch_rate"] * obs["ang_vel"][1]
                    + p["k_vel"] * (obs["v_cmd"] - obs["lin_vel_body"][0]))
        a = np.zeros(self.nu)
        for side, ph in (("left", 0.0), ("right", np.pi)):
            s = np.sin(phi + ph)
            a[ix[f"{side}_hip_pitch"]] = p["hip_offset"] + ramp * (-p["hip_amp"] * s) + fb_pitch
            a[ix[f"{side}_knee"]] = ramp * p["knee_amp"] * max(0.0, np.sin(phi + ph + p["knee_phase"]))
            a[ix[f"{side}_ankle_pitch"]] = ramp * p["ankle_amp"] * np.sin(phi + ph + p["ankle_phase"])
            a[ix[f"{side}_hip_roll"]] = ramp * p["hip_roll_amp"] * np.sin(phi) + p["k_roll"] * g[1]
            a[ix[f"{side}_ankle_roll"]] = -p["k_ankle_roll"] * g[1]
            a[ix[f"{side}_shoulder_pitch"]] = ramp * p["arm_swing"] * s
        a[ix["waist_pitch"]] = p["waist_pitch"]
        return a
