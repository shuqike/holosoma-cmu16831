# FastSAC and SuperMimic on G1

The CSVs cover the original Isaac Gym comparison and the matched-sample MuJoCo
Warp experiments. Each method and configuration has one training seed per simulator.

| File | Contents |
| --- | --- |
| [Training curves](training_curves.csv) | One row per logged training point. Plot mean episode reward, duration in seconds, or weighted linear and yaw tracking rewards against simulator steps or elapsed seconds. |
| [Wall-clock time](training_wall_time.csv) | Measured runtime at the comparison budgets, including the longer 51.2M-step Isaac Gym SuperMimic run. |
| [Checkpoint evaluation](checkpoint_evaluation.csv) | Frozen-policy mean episode return, duration and tracking errors. Each Isaac Gym row averages 1,536 episodes across three evaluation seeds. Each Warp row averages 1,024 episodes across two seeds for one terrain, push and command setting. |

**Reading the curves.** Each simulator step counts one environment transition.
The training columns come from TensorBoard tags `Train/mean_reward`,
`Train/mean_episode_length`, `Episode/rew_tracking_lin_vel` and
`Episode/rew_tracking_ang_vel`. One episode control step lasts 0.02 seconds.
The Warp UTD 0.4 run is the SuperMimic comparison used in the presentation.
UTD 0.8 is a separate experiment. The Warp FastSAC logger last emitted reward
at 20,074,496 steps, before the evaluated 20,480,000-step checkpoint.

**Reading the clocks.** The time coordinate in the training curves measures wall
seconds since the first TensorBoard event. It includes any later pauses, including
the mid-run checkpoint evaluation in Isaac Gym SuperMimic. For the presentation's
runtime comparison, use the wall-clock CSV. Its matched-budget Isaac Gym entries
measure launcher start through budget logging. Its 51.2M entry excludes the
443-second evaluation pause. The Warp times run from training-function entry
through the last optimizer iteration and include setup and compilation.
