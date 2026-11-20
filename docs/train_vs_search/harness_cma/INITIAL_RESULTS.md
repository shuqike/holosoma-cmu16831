# Initial results: G1 harness, black-box baseline, first sensitivity sweep

**Setup:** Unitree G1 (29 DoF, MuJoCo Menagerie), CPU MuJoCo 3.17. Control at 50 Hz with joint-position
offsets from a bent-knee pose. Command: 0.5 m/s forward. Test episodes last 10 s and use held-out reset seeds
100–109, which were never used in training.

## Controllers
| controller | what it is |
|---|---|
| pd_stand | holds the nominal pose (sanity check: should stand) |
| random | uniform random offsets of ±0.5 rad (sanity check: should fall) |
| cma_gait (v1) | 15-parameter oscillator gait plus balance-feedback gains, tuned with CMA-ES (pop 24, 150 generations), 1 seed, 6 s episodes, no slip penalty |
| cma_gait_v2 | same, but trained from scratch for 200 generations on 3 seeds × 10 s, with slip weight 2 |
| cma_gait_v3 | same as v2, but warm-started from v1 with slip weight 0.5 |
| cma_gait_v4_dr | warm-started from v3 and trained for 250 generations with **domain randomisation**. Each candidate is scored on 4 randomly drawn simulators per generation: friction 0.6–1.2×, timestep 2/2.5/4 ms, contact timeconst 0.01–0.03, kp 0.75–1.25×, delay 0–1 step, payload 0–3 kg. These ranges are a design choice, roughly the inner half of the test sweep. |
| cma_gait_v5 | warm-started from v4_dr with the same randomisation, 250 generations, plus two new fitness terms: **sideways drift** (−1 per m of sideways displacement per s) and **step symmetry** (−0.5 × symmetry index per s survived; no detectable alternating steps counts as the worst case, 1). Weights are a design choice. |

Training fitness per control step: 0.5 alive bonus + speed tracking in [−1, 1] − 0.5·|lateral velocity|
− slip_w × stance-foot sliding speed (m/s). This function and its weights are design choices.

## Compute (RQ1), `figures/cma_compute_curve.png`
| run | physics steps | wall-clock (24 CPU workers) |
|---|---|---|
| v1 | 8.8 M | 3.1 min |
| v2 | 63 M | 12.4 min |
| v3 (on top of v1) | 64 M | 14.6 min |
| v4_dr (on top of v3) | 79 M | 10.2 min |
| v5 (on top of v4_dr) | 82 M | 10.3 min |

## Nominal evaluation (10 held-out seeds, 10 s; falls = count, other values = medians)
| | falls | mean vx m/s | speed err | lateral drift m | CoT | foot slip m/s | step time s | step-time CV |
|---|---|---|---|---|---|---|---|---|
| pd_stand | 0/10 | 0.00 | 0.50 | 0.00 | – | 0.00 | – | – |
| random | 10/10 | −0.11 | 0.72 | 0.08 | – | 1.82 | – | – |
| cma_gait v1 | 4/10 | 0.48 | 0.069 | 0.25 | 1.58 | 0.27 | 0.07 | 0.82 |
| cma_gait_v2 | 5/10 | 0.03 | 0.48 | 0.00 | – | 0.00 | – | – |
| cma_gait_v3 | 3/10 | 0.49 | 0.055 | 0.15 | 1.46 | 0.26 | 0.08 | 0.78 |
| cma_gait_v4_dr | 0/10 | 0.37 | 0.12 | 1.01 | 2.33 | 0.25 | 0.06 | 1.10 |
| **cma_gait_v5** | **0/10** | 0.32 | 0.18 | **0.18** | 1.79 | **0.17** | **0.17** | **0.06** |

Step symmetry index (Robinson et al. 1987; 0 = symmetric): v1 0.12, v3 0.13, v4_dr 0.73, **v5 0.01**.

Falls in the sensitivity sweep (125 runs per controller, `figures/sensitivity.png`), split by whether the
setting lies inside the v4 training ranges:

| | all | inside DR ranges (65) | outside DR ranges (60) |
|---|---|---|---|
| pd_stand | 0/125 | 0 | 0 |
| cma_gait v1 | 81/125 | 34 | 47 |
| cma_gait_v3 | 74/125 | 22 | 52 |
| cma_gait_v4_dr | 39/125 | 10 | 29 |
| **cma_gait_v5** | **25/125** | **0** | 25 |

By setting, v4_dr never falls under any friction or delay value tested. Its remaining falls are at timestep ≥ 4 ms,
kp 0.5 or 1.5, and payload ≥ 3 kg. v5 falls only at the five most extreme untrained settings (timestep 5 ms, contact
timeconst 0.04, kp 0.5, payload 6 and 10 kg; 5/5 each) and never anywhere else.

## Findings
1. **The metrics separate the controllers as expected.** pd_stand stands, random falls, and the CMA gaits move forward.
2. **A strong slip penalty made CMA-ES stop walking (v2).** It converged on standing still, because sliding cost
   about as much as walking earned. Even so, the crouched v2 pose falls in half the held-out episodes.
3. **Training on more seeds and longer episodes, starting from v1, helped a little (v3).** v3 has fewer falls (3/10 vs 4/10),
   tracks speed better (0.49 vs 0.48 m/s) and drifts less sideways. It still shuffles: foot slip only fell
   from 0.27 to 0.26 m/s, and steps stay very short (0.08 s) and irregular.
4. **Without randomisation, none of the gaits is robust to simulator changes.** All three CMA gaits break when actuator stiffness drops,
   the timestep is 4 ms or more, contact is softer, friction is high, or 3 kg or more is added to the torso.
   Their nominal setting is close to the best one, which suggests overfitting to the simulator rather than
   genuine walking. This is the kind of RQ2/RQ4 effect the project set out to measure.
5. **Domain randomisation roughly halves the falls (v4_dr), including settings outside its training ranges**
   (29/60 vs 52/60 for v3). It never falls at nominal settings (0/10). The cost is gait quality: it is slower (0.37 m/s),
   drifts 1 m sideways in 10 s, is clearly asymmetric (step symmetry index 0.73 vs 0.13) and uses more energy
   (CoT 2.33 vs 1.46). It still shuffles (foot slip 0.25 m/s), so the robustness comes from a cautious limp,
   not from real stepping. The gait metrics show this trade-off, and survival time alone would hide it.
6. **Adding drift and symmetry terms produced real, regular stepping without losing robustness (v5).** Step time
   rose from 0.06 s to 0.17 s and became regular (CV 1.10 to 0.06). The gait is symmetric (index 0.01), foot slip
   fell to 0.17 m/s and sideways drift to 0.18 m. Robustness also improved: no falls anywhere inside the training ranges,
   25/125 sweep falls in total (against 39 for v4_dr) and 0/10 at nominal. The remaining cost is speed: 0.32 m/s
   against the 0.5 m/s target. This is the best black-box controller so far and a reasonable CMA-ES entry for RQ1.

## Next steps
- Close the speed gap (v5: 0.32 vs 0.5 m/s), for example with a stronger tracking weight or by letting stride frequency adapt to speed.
- Run CMA-ES under several compute budgets and seeds, so RQ1 compares methods at matched compute with error bars.
- Try a richer gait parameterisation (for example, foot clearance and swing-leg retraction); the 15-parameter oscillator may
  simply not be able to produce real stepping.
- Plug a real RL walking policy (MuJoCo Playground on GPU) and an MPPI controller into the same harness.
- Add cross-simulator transfer (MJX / Warp) for RQ3.

Sweep ranges, the fitness function and the slip weights are design choices, not taken from the literature.
Code: `scripts/tvs_harness/g1env.py` (environment and metrics), `controllers.py`,
`train_cma.py` (`--seeds --train_s --slip_w --drift_w --sym_w --init --sigma --dr`), `evaluate.py`.
