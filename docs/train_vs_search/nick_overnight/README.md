# Train or Search? Spending Compute on Humanoid Walking

Nick Cheng's Unitree G1 experiments. Start with the [15-minute FastSAC and CMA-ES comparison](matched_budget.png), the [path-feedback ablation](steering.png) and the [test on three newly trained policies](fresh_transfer.png).

## Course question and attribution

Seo et al. trained humanoid walking policies in 15 minutes on one RTX 4090 and demonstrated transfer to hardware. FastSAC learns a function that maps observations and a desired velocity to joint actions, using simulated experience and a critic that scores those actions. Here, CMA-ES repeatedly samples parameter vectors for a hand-designed gait, scores their rollouts and updates the sampling distribution. Both spend compute **offline**. Our limited **online** planner tries alternative speed commands from the current robot state during the walk. [Original paper and Figure 3](https://arxiv.org/html/2512.01996v1).

| Contribution | Evidence in this study |
|---|---|
| Rozhan Kiani | The 15-minute training and CMA harness, 24-parameter Warp gait and fixed-command evaluation. Nick branched from `experiment/fastsac-cma-mjwarp` at `f8edeeb`. |
| Kerem Gurbey | Original and actor-only simplicial embedding (SEM) policies from Isaac Gym. Five paired training seeds, each exported at 10,000 iterations. SEM replaces the actor's final activation with grouped softmax. Branch `experiment/fastsac+sem` at `7814a2e`. |
| Shuqi Ke | Packaged the separate SuperMimic motion-tracking experiment (`daab83c`) and contributed the separate heightfield correction (`b9e5389`). The results here use Rozhan's branch revision. |
| Nick Cheng | Matched three-seed GPU comparison, frozen deployment evaluator, stiffness and transfer tests, target adaptation, speed calibration, online planning, path feedback, factorial controls and independent endpoint retest. |

Babak Tarivirdilouyasl and Ziyou Lyu are listed on the proposal. The available branch history did not establish their individual experimental contributions. Nick used Codex as a collaborator for implementation, experiment execution, analysis and presentation preparation. The tested questions cover compute allocation, simulator sensitivity and transfer. The proposal's fixed-token LLM-controller comparison remains open.

## Equal-budget reproduction

Each of three paired seeds (11, 22, 33) received an independent RTX 6000 Ada allocation on Babel. Each allocation ran FastSAC for 900 seconds, then the 24-parameter CMA gait for a separate 900 seconds, with 4,096 MuJoCo Warp environments. The timers include process startup and use prewarmed compiler caches. FastSAC saved every 250 iterations. We selected the last complete nonzero checkpoint written within its budget. CMA used 64 candidates, 64 environments per candidate, adaptive rollout lengths and its final complete distribution mean. It uses the saved task configuration. Training always ran first and allocations could share a host with other workloads.

Both methods use the same task reward, robot, randomization and command distribution. The optimizers and the policy classes differ, so the experiment compares these two implemented pipelines. Each evaluation starts with fresh environment state and seed 31415. Eight fixed commands × 128 environments × two test settings × two methods × three training seeds gives 12,288 frozen evaluation episodes of up to 20 s. Settings are flat ground without pushes, or mixed terrain with pushes. Distances integrate body-frame forward velocity while alive. The fixed-horizon forward error counts zero speed after a fall. The previously available velocity errors use surviving steps after two seconds. Full results for standing, backward, lateral, turning and combined commands are in the command table.

At the 0.6 m/s forward command the target is 12 m. Values below are mean ± sample standard deviation across the three independent training seeds. Fall counts pool 128 test environments per seed.

| Setting | Controller | Forward travel (m) | Speed MAE (m/s) | Falls | Mean survival (s) |
|---|---|---:|---:|---:|---:|
| Flat | FastSAC | 7.96 ± 0.94 | 0.2048 ± 0.0454 | 6/384 | 19.70 |
| Flat | CMA gait | 0.03 ± 0.06 | 0.6084 ± 0.0015 | 384/384 | 1.36 |
| Mixed + pushes | FastSAC | 5.82 ± 0.78 | 0.3252 ± 0.0355 | 70/384 | 18.24 |
| Mixed + pushes | CMA gait | 0.07 ± 0.08 | 0.6058 ± 0.0015 | 384/384 | 1.37 |

[Matched-budget figure](matched_budget.png) · [Every command and seed](gpu_by_command.csv) · [Mean, spread and range](gpu_forward_summary.csv) · [Actual budget endpoints and hashes](gpu_budget.csv) · [Raw endpoint JSON and configs](gpu/) · [Paper comparison figure](paper_comparison.png) · [Logged reward time series](gpu_learning.csv).

For the paper comparison we read approximately 4.4, 22.8 and 24.4 off the G1 Rough FastSAC line in Figure 3 at 5, 10 and 15 minutes. The local logger exposes both weighted and raw tracking reward. The paper's precise scalar aggregation is unverified. The panels identify the different series. Distances and errors in the matched frozen-policy evaluation support the physical-performance comparison.

Taking the last available raw scalar at or before each time mark gives local means of 3.63, 15.54 and 18.12. The 15-minute measurements ranged from 17.32 to 19.26. The last eligible saved checkpoints were at iterations 7,000, 7,500 and 7,250 for seeds 11, 22 and 33, respectively. In the same wall time, CMA completed 106, 108 and 108 generations (62.1–63.0 million simulated environment transitions). FastSAC used approximately 28.7–30.7 million transitions up to its selected checkpoints.

## What improves a frozen walking policy?

The native CPU target uses the Holosoma G1 29-DoF plane scene, 5 ms physics, 50 Hz control, a common 0.5 s stance preparation and 10 s test horizon. The controller reads the actor's 100-dimensional observation and outputs 29 joint actions. We verify joint order, gains and actor dimensions using the ONNX metadata. Forward error uses world x velocity with zero velocity imputed after a fall. Distance is net world x displacement. A fall is a pelvis height below 0.45 m or a tilt above 60 degrees. The task uses ideal simulator state and a fixed gait clock in the target. These conventions differ from those of the 20 s Warp evaluation.

**Speed calibration.** Grid search selects `g` from {0.8, 1.0, 1.2, 1.4, 1.6} by mean full-horizon speed MAE. Each policy receives 40 flat calibration rollouts at 0.3 and 0.6 m/s (four initial states for each command and gain). The frozen actor sees `min(1, g × desired_speed)`. Ten fresh starts, two held-out commands (0.5 and 0.75 m/s), and three conditions (nominal, lateral push, stiffer actuator) give 60 tests per policy per arm. All ten policies improved forward error in aggregate and all three arms completed all 1,800 held-out walks.

| Family (5 training seeds each) | Original MAE | Fixed 1.2× | Calibrated | Original → calibrated absolute end offset |
|---|---:|---:|---:|---:|
| FastSAC | 0.226 | 0.196 | 0.180 m/s | 0.82 → 1.07 m |
| FastSAC + SEM | 0.216 | 0.181 | 0.162 m/s | 0.44 → 0.60 m |

An additional flat-ground test gives a stronger control. At 0.5 m/s, original, fixed 1.6×, leave-one-seed-out gain and individually selected gain achieved 0.156, 0.097, 0.100 and 0.098 m/s MAE. At 0.75 m/s the three gain choices all achieved 0.238 m/s. At 0.15 m/s the fixed high gain increased MAE from 0.054 to 0.059 m/s, while individual calibration gave 0.051. At 1.0 m/s all commands saturate at the same cap, and all four arms produced identical distances. This supports a common speed bias with a small-command exception. [Calibration figure](calibration.png) · [Per-seed data](calibration_by_seed.csv) · [Calibration and test episodes](calibration.csv) · [Stronger controls](calibration_control.csv).

**Straight-line feedback.** A speed gain can amplify drift as the robot walks farther. We exposed the path-relative heading and lateral position to a small outer loop. It supplies the actor with a yaw-rate command `clip(−1.2 × heading − 0.65 × lateral_offset, −0.5, 0.5)`. Heading-only feedback sets the second coefficient to zero. The constants were fixed before these tests. A 2 × 3 design crosses speed gain on/off with yaw feedback off/heading/path. Each of ten actors received both speeds, both push settings and ten fresh resets in all six arms (2,400 walks). All completed the full 10 s. The pilot and final measurement reran the four overlapping arms, with matching trajectories by endpoint distance.

| Speed command | Steering | Forward MAE (m/s) | Absolute end offset (m) | RMS lateral error (m) | Absolute joint work (J) |
|---|---|---:|---:|---:|---:|
| Original | Off | 0.227 | 0.730 | 0.428 | 679 |
| Calibrated | Off | 0.174 | 0.983 | 0.561 | 755 |
| Original | Heading | 0.217 | 0.265 | 0.208 | 675 |
| Calibrated | Heading | 0.160 | 0.320 | 0.246 | 751 |
| Original | Path | 0.219 | 0.070 | 0.132 | 679 |
| Calibrated | Path | 0.161 | 0.068 | 0.146 | 754 |

The gain accounts for most of the speed benefit. Path feedback accounts for most of the end-offset benefit. Combining them cut MAE by 29% and end offset by 91% from the original, with about 11% more total absolute joint work over a longer walk. Joint work sums absolute torque times joint speed over all joints and physics steps after the stance preparation. It measures simulated mechanical effort. An onboard implementation would need reliable heading and cross-track localization. [Path and paired-seed figure](steering.png) · [Factorial figure](factorial.png) · [All walks](steering.csv) · [Seed summaries](steering_by_seed.csv).

**Fresh-policy test.** We then locked the correction at a single gain of 1.6 and the same yaw coefficients. Our three new Warp training seeds supply independent policies from a different training backend. Each sees three velocities, two push conditions and ten new resets per arm on the native CPU target. We export the final Warp CMA policy from its own PyTorch implementation and compare the export to that implementation on 50 randomized states per seed. [Retest figure](fresh_transfer.png) · [All 900 walks](warp_transfer.csv) · [Per-seed results](warp_transfer_by_seed.csv).

| Controller | Forward MAE (m/s) | Absolute end offset (m) | Net forward distance (m) | Falls |
|---|---:|---:|---:|---:|
| Fresh CMA mean | 0.596 | 0.045 | 0.79 | 180/180 |
| Fresh FastSAC | 0.274 | 0.902 | 3.45 | 0/180 |
| + fixed 1.6× gain | 0.267 | 0.934 | 3.57 | 0/180 |
| + path feedback only | 0.264 | 0.147 | 3.54 | 0/180 |
| + gain and path feedback | 0.254 | 0.208 | 3.69 | 0/180 |

All three FastSAC seeds walked straighter with the combined wrapper. Only seed 22 improved speed MAE (0.305 to 0.241 m/s). Seeds 11 and 33 changed from 0.228 to 0.229 and 0.288 to 0.292, respectively. Path feedback alone gave the smallest end offset. The frozen CMA gaits fell early, so their small terminal lateral offsets reflect short trajectories.

We also repeated the original 40-walk gain selection protocol on each of the three new actors and tested at the two held-out speeds across flat, pushed and stiffer settings. The selected gains were 1.2, 1.6 and 1.4 for seeds 11, 22 and 33. Mean speed MAE fell from 0.2849 to 0.2771 m/s (2.7%). Fixed 1.2× achieved 0.2766 m/s. All four arms completed all 720 test walks. Speed calibration had a much smaller effect for these training endpoints. Their backend and training duration both differ from the team's 10,000-iteration actors. [Recalibration data](warp_calibration.csv) · [Seed-level comparisons](warp_calibration_by_seed.csv).

## Online search and negative results

**Online planning.** Every 0.5 s the planner forks the current simulator state and actor's previous action, tries five gains, and runs the frozen actor for 5 or 25 control steps per candidate. It uses the known simulator dynamics and current state. Five separately trained FastSAC policies, two speeds, two conditions and five fresh resets give 100 test walks per arm. A single-candidate replay check reproduced the original trajectory exactly. Replan timings measure this synchronous, single-core implementation. A replan over 20 ms blocks one control tick even though planning happens only every 25 ticks.

| Arm | Forward MAE (m/s) | Absolute end offset (m) | Additional lookahead control steps per 500 real steps | Typical replan | Replans above 20 ms |
|---|---:|---:|---:|---:|---:|
| Original | 0.231 | 1.003 | 0 | — | — |
| Calibrated | 0.184 | 1.272 | 0 | — | — |
| Online, H=5 | 0.201 | 1.373 | 500 | 12.2 ms | 0/2,000 |
| Online, H=25 | 0.183 | 1.389 | 2,500 | 61.6 ms | 2,000/2,000 |

Typical latency is the median of episode-level median replan times. The horizon-25 result improves average forward error by 0.0014 m/s over offline calibration here. This is a search over one command variable using the existing actor. The experiment leaves open what broader whole-body MPC or asynchronous planning can achieve. [Online planning figure](online_planning.png) · [Per-seed measurements](online_by_seed.csv) · [All planner episodes](online.csv).

**Stiffness and transfer.** Nick's first three-seed CMA study randomized actuator stiffness during training. At 1.25× test stiffness, falls fell from 10/30 to 0/30, entirely through recovery of seed 22. At 0.50× both training regimes fell in all 30 trials. This is a 15-parameter gait on the Menagerie model. The matched GPU experiment uses a separate 24-parameter gait. [First study, figure and six frozen parameters](../nick_stiffness/README.md).

In a new 0.5 m/s fixed-command check, the six frozen Menagerie gaits averaged 4.44 m and 3/60 falls on their source setup. On the Holosoma target they averaged 0.65 m and 60/60 falls. Transplanting either the source preparation pose, its servo gains, or both left the fall count at 60/60 for each setting. Direct target adaptation with warm and cold starts (three optimizer seeds each, 30 generations × 24 candidates × 4 resets) still produced 60/60 falls at the final snapshot. The two robot assets, contact geometry, servo implementation and integration settings can all contribute. Both source/target checks use native MuJoCo. The tests establish a setup mismatch and do not isolate an individual contact parameter. In the separate Isaac Gym checkpoint comparison the ten frozen actors all completed their nominal target walks. The released FastSAC anchor reached 4.01 m, the five team FastSAC actors averaged 3.49 m and the five SEM actors averaged 3.55 m. SEM improved nominal distance on three of five seeds.

[Transfer figure](transfer.png) · [Common deployment episodes](deployment.csv) · [Paired pose and gain interventions](gain_transfer.csv) · [Target adaptation snapshots](adapt_summary.csv) · [Adaptation parameters](adapted_parameters/) · [Reproduction commands](PROTOCOL.md).
