# Frozen FastSAC / FastSAC+SEM transfer

This study evaluates existing policies without additional training. Each policy
runs in its training simulator and in the other simulator. The source controls
help distinguish poor source behavior from degradation after transfer. This
examines simulator dependence on one walking task; it does not establish
multi-task or physical-robot generalization.

## Protocol

The executable specification is [protocol.json](../scripts/sim2sim/protocol.json).

- Methods: FastSAC and actor-only FastSAC+SEM.
- Training sources and evaluation targets: Isaac Gym Preview 4 and MuJoCo Warp.
- Checkpoints: five training seeds per method/source, selected just before the
  startup-inclusive 900 s and 1,800 s deadlines in the existing 30-minute runs.
  These are 40 policies, evaluated in both simulators: 80 combinations.
- Each combination: 64 trials for each of five command cases, 20 s per episode,
  50 Hz control and 200 Hz physics. The complete study has 25,600 episodes.
- Commands `(vx, vy, yaw rate)`: `(0.5,0,0)`, `(0,0.3,0)`, `(0,-0.3,0)`,
  `(0.3,0,0.5)`, `(0.3,0,-0.5)`, in m/s and rad/s, expressed in the body frame.
- Flat ground, friction 1, restitution 0; no pushes, parameter randomization,
  action delay, observation noise, or adaptive reward curriculum. We retain
  configured base reward weights and nominal actuator gains.
- Fall: pelvis/root height below 0.35 m, or total body tilt above 60 degrees.
  Falls take priority over timeout. Nonfinite states/actions/rewards are job
  failures, not physical falls. Contact-based training termination is not used.
- Shared initial variations: joint offsets within ±0.02 rad, root roll/pitch
  within ±2°, yaw within ±5°, root linear/angular velocities within ±0.02 in
  their respective units, and a shared random gait phase with opposite legs
  separated by pi. Joint velocities start at zero. The trial generator does
  not depend on method, training seed, or simulator.
- Deterministic `tanh(mean)` policy actions; saved observation normalization
  remains frozen. No policy fitting, calibration, or simulator-specific tuning.

The pilot uses training seed 1, the 900 s checkpoints, all eight source/method/
target combinations, and trials 0–7 per case: 320 recorded episodes. All jobs
retain the same 64 simulator slots so trial identity and parallelism do not
change between pilot and full runs. Pilot episodes are reused by the full
analysis; the remaining slots may still be simulated during a resumed batch,
but their previously completed measurements are not recorded twice.

This is controlled evaluation, distinct from randomized training. Frozen-policy
scores need not equal the earlier training curves. Evaluation wall time is
recorded separately and does not extend the checkpoints' original training budgets. Body-frame forward commands
do not impose an absolute heading or path constraint.

## Implementation

| Component | Responsibility |
|---|---|
| `scripts/sim2sim/protocol.json` | Explicit experiment settings |
| `scripts/sim2sim/prepare.py` | Select, verify, and package existing captures |
| `scripts/sim2sim/runner.py` | Job ordering, GPU lock, retries, progress, provenance |
| `scripts/sim2sim/worker.py` | Load only actor/normalization, check ONNX parity, run cases |
| `src/holosoma/holosoma/evaluation/sim2sim_env.py` | Controlled resets and measurements before automatic resets |
| `scripts/sim2sim/analyze.py` | Seed-level summaries, paired effects, plots |
| `scripts/sim2sim/common.py` | Atomic publication, fingerprints, validation, trial generation |

The worker does not create an optimizer, critic, or replay buffer and does not
restore training curriculum state. It checks the saved SEM setting explicitly:
SEM has no parameters, so weight shapes alone do not identify the architecture.
It compares checkpoint and YAML interfaces, checks all policies against a
common reference configuration, verifies joint ordering and action scaling,
and compares eight probe outputs against the matching saved ONNX export.
It verifies the realized initial joint/root state after each reset, nominal
actuator settings, and unchanged reward weights.
It hashes actor and normalization state before and after every published case,
and rejects different initial-condition manifests across policy evaluations.
The MuJoCo target must actually use Warp; there is no CPU fallback.

Isaac Gym is imported before Torch in a file-based launcher. The two simulator
runtimes use separate processes and Conda environments.

## Coordinate adapter

We preserve the angular-velocity observation convention each frozen checkpoint
learned, while measuring physical body-frame angular velocity consistently.
Isaac Gym exposes world-frame root angular velocity. The current MuJoCo Warp
view exposes the free joint's body-frame angular velocity. The training helper
inverse-rotates either raw vector, so the learned conventions differ.

| Policy training source | Observation supplied in either target simulator |
|---|---|
| Isaac Gym | Physical body-frame angular velocity |
| MuJoCo Warp | The same extra inverse rotation of body-frame velocity used in its training observations |

The adapter replaces only the angular-velocity observation hook; term order,
scales, actor weights, and saved normalization remain unchanged. It performs no
learning or tuning. The same-source path reproduces the original observation
formula. Both transfer directions reproduce the source formula from the
target's native state.

Initial angular-velocity variations are specified as physical world-frame
vectors and converted to each backend's native API. Reset audits convert them
back to world coordinates before comparing with the prescribed initial state.
For evaluation, yaw RMSE, yaw tracking score, and the angular components of the
fixed-weight return use physical body-frame velocity for every policy. The
angular tracking and angular-velocity penalty reward formulas and weights are
retained, with evaluation-only coordinate-aware signal hooks. These evaluation
returns are not the original backend-specific training reward statistics.

`evaluation/frames.py` contains simulator-free conversion rules;
`evaluation/signals.py` binds them to Holosoma's tensor/quaternion operations.
Every worker audit and published case records `source-aware-angular-v1`.
Older, unadapted publications are ineligible for reuse. Unit tests cover all
four source/target combinations at upright, rotated, and tilted orientations,
as well as physical initial-velocity round trips. The EC2 pilot must still
validate the live simulator integration.

MuJoCo's local rotational-velocity convention is documented in its
[overview](https://mujoco.readthedocs.io/en/3.1.6/overview.html#floating-objects).

## Workflow

Run commands from the repository root unless the command includes `cd`.
Configure an SSH alias such as `holosoma-aws` and verify its host key once.
The scripts do not launch or terminate EC2 instances. Use the existing GPU
instance setup or a fresh Ubuntu 24.04 x86-64 GPU instance with a working
NVIDIA driver. The setup script retains that driver.

### 1. Prepare and upload — source machine

```bash
bash scripts/upload_sim2sim.sh holosoma-aws
```

This runs preparation and transfers code plus selected PT/ONNX files and
metadata to `~/holosoma-cmu16831`. It does not upload historical logs, results,
or videos. Checkpoint packaging uses only the standard library; it does not
load policies. Run `bash scripts/prepare_sim2sim.sh` separately to inspect the
packaging step. Inputs default to `aws-results/{isaacgym,mjwarp}/budget_1800s`;
the package is written to the ignored `sim2sim-inputs/` directory. Preparation
is idempotent and reuses unchanged files. It records exact capture times and
transition counts from capture metadata or a matching-step training log;
it does not infer transitions from a checkpoint filename.

### 2. Set up or verify dependencies — EC2

```bash
cd ~/holosoma-cmu16831 && bash scripts/setup_sim2sim.sh
```

Setup creates or reuses `hsgym` (Python 3.8) and `hsmujoco` (Python 3.10), checks
simulator imports/CUDA (including GymTorch's extension build), records package
versions, and runs simulator-free workflow tests. Setup and workers put the
selected environment's `bin` directory first on `PATH` so native build tools
such as Ninja can be found without manual Conda activation.
Fresh installation pins Torch 2.4.1 CUDA 12.1, MuJoCo 3.3.7, Warp 1.10.0, and
the MuJoCo Warp checkout `09ec1da`. Evaluation dependencies are installed from
`requirements-runtime.txt`; Holosoma is installed without its full training,
notebook, S3, and robot-SDK dependency chain. This avoids the previous broad
resolver backtracking. This is an evaluation runtime, not a training installer.
System package installation waits up to ten minutes for a dpkg lock held by
boot-time automatic updates. A setup tmux session closes when setup exits;
inspect its saved `run.json` and `console.log` to distinguish success from failure.

Existing runtimes are checked and reused without automatic dependency upgrades.
If an existing environment is incomplete, inspect its setup log and run:

```bash
bash scripts/setup_sim2sim.sh --repair
```

An interrupted fresh installation is detected and continued on the next normal
setup invocation. Logs and `pip freeze` files are saved under
`logs/sim2sim/setup/`. `HOLOSOMA_CONDA_ROOT` can select an existing Conda root.

Isaac Gym Preview 4 requires NVIDIA's download and license. If the direct
archive download fails, provide an archive obtained from NVIDIA:

```bash
ISAACGYM_ARCHIVE=/path/to/IsaacGym_Preview_4_Package.tar.gz bash scripts/setup_sim2sim.sh --repair
```

Package versions match the recorded MuJoCo training stack where available;
the pilot still has to establish runtime integration. Saved configurations
and file hashes do not prove numerical identity across physics engines.

### 3. Start continuous downloading — source machine

```bash
caffeinate -is bash scripts/sync_sim2sim.sh
```

On systems without `caffeinate`, run `bash scripts/sync_sim2sim.sh`.
The wrapper pulls `logs/sim2sim/` into `aws-results/sim2sim/` every 30 seconds,
including setup and worker logs, progress, metrics, and generated plots.
It excludes caches, temporary files, source snapshots, code files, source
patches, and `git.json` (which embeds a source diff). Run metadata, configuration
files, and provenance hashes are included. Source snapshots remain on EC2;
plotting and status checks do not require them. Connection failures are retried.
An SSH alias can be passed as a positional argument; the underlying sync
script also accepts explicit remote/local directory overrides.

### 4. Run and review the pilot — EC2

```bash
tmux new-session -s sim2sim-pilot 'cd ~/holosoma-cmu16831 && bash scripts/run_pilot_sim2sim.sh'
```

Detach with Ctrl-b then d. The script runs eight combinations and generates
pilot summaries and plots automatically. Check `pilot_status.json`, episode
counts, parity/frozen-state audits, and the source-simulator controls before
starting the full study. Pilot plots use one training seed and do not estimate
population uncertainty. Successful execution does not imply good walking.
Do not select checkpoints or tune evaluation settings to favor a method after
seeing the pilot's comparative performance.

Inspect progress at any time without loading a simulator:

```bash
bash scripts/status_sim2sim.sh --stage pilot
```

### 5. Run the full study — EC2

```bash
tmux new-session -s sim2sim-full 'cd ~/holosoma-cmu16831 && bash scripts/run_full_sim2sim.sh'
```

The full script first verifies/completes the pilot, fills missing full-study
measurements, and generates full summaries/plots. Source controls run before
cross-simulator evaluation. Re-run the same script after interruption; it
reuses verified cases/trials and preserves failed attempts. It stops on the
first failed job so a systematic error does not consume the remaining budget.
A per-job timeout defaults to 1,800 s and can be set with
`--job-timeout-seconds`. Status for the full matrix:

```bash
bash scripts/status_sim2sim.sh
```

### 6. Final download and analysis — source machine

Stop the continuous loop with Ctrl-C, then run:

```bash
caffeinate -is bash scripts/sync_sim2sim.sh --once && bash scripts/analyze_sim2sim.sh
```

Analysis uses the existing `holosoma-plots` environment, an active Conda
environment, or `SIM2SIM_ANALYSIS_PYTHON`. It needs NumPy and Matplotlib, but
neither simulator. On EC2 it uses the recorded `hsmujoco` interpreter.
`--stage pilot` selects pilot analysis; `--root PATH` selects another study root.
Analysis rejects incomplete matrices rather than silently averaging fewer
policies or episodes. It can be repeated without rerunning simulation.

## Progress, provenance, and resuming

`logs/sim2sim/latest.json` identifies the current study directory. Study identity
includes the input manifest, evaluation code and robot-asset hashes, runtime
package versions, native Gym bindings / Warp source, GPU model, and driver.
A changed identity creates a separate study; incompatible outputs are not
silently merged. Generated converted robot assets are excluded from the
source fingerprint. Documentation, plotting, and controller-only edits do not invalidate the
measurements. Analysis records its own source hashes and snapshots.

```text
logs/sim2sim/
  setup/                       installation/import logs, freeze files, interpreter paths
  controllers/                 pilot/full controller logs
  latest.json
  study_<identity>/
    study.json, manifest.json, source_inventory.json, git.json
    source/                    executable Python/JSON source snapshot
    pilot_status.json, full_status.json
    jobs/<checkpoint>_to_<target>/
      job.json, status.json
      attempts/<timestamp>/
        request.json, run.json, console.log, error.json (if a Python error occurs)
        environment.json, evaluation_config.yaml, audit.json, progress.json
        initial_conditions/<case>.json
        telemetry/<case>.csv.gz
        cases/<case>.json
        realized_model.xml     MuJoCo scene specification
        realized_model.mjb     Compiled MuJoCo runtime model
        worker_result.json     published after successful worker execution
    analysis/{pilot,full}/
```

Each attempt records its command, process status/exit code, timing, and output
paths. For MuJoCo targets, `audit.json` records checksums for the compiled
runtime model (`.mjb`) and the scene specification (`.xml`). The binary preserves
runtime model settings that may differ from the scene specification.
Native crashes remain visible in console/fault-handler logs even when
Python cannot write `error.json`. Verified completed cases from an attempt
remain reusable if a later case fails. Temporary or malformed publications
are ignored and reported; conflicting verified episodes produce an error.
A process exiting zero without the expected verified episodes is not success.
Retries start the missing episodes from their prescribed initial states;
they do not resume a partially completed trajectory. Setup and evaluation share a GPU/runtime lock. The inherited lock
prevents a surviving worker from racing a newly started controller.

The status command reads downloaded metadata without probing the GPU. Its
`complete` label means all requested episodes are verified, not that every
historical attempt exited successfully. Full failure history remains intact.
All generated inputs and outputs are ignored by Git.

## Metrics and interpretation

- `fall_fraction`: fraction ending below the height limit or above the tilt limit.
- `duration_s`: observed episode duration, capped at 20 s.
- `linear_tracking_score`, `yaw_tracking_score`: integral of the raw tracking
  term `exp(-squared error/0.25)` divided by 20 s, with zero credit after a fall.
- `planar_velocity_rmse_mps`: square root of mean squared **vector** error,
  `sqrt(mean((vx-vx_cmd)^2+(vy-vy_cmd)^2))`, over observed pre-termination time.
- `yaw_velocity_rmse_radps`: `sqrt(mean((yaw_rate-yaw_cmd)^2))` on that interval.
- `episode_return`: accumulated fixed-weight, timestep-scaled environment reward.

RMSE is conditional on time before termination and must be read with falls and
episode duration; a policy that falls early can otherwise appear accurate.
Telemetry records the first step, every 50 control steps, and termination.
Detailed per-episode statistics include every measured control step.

Analysis writes `episodes.csv`, `per_training_seed.csv`, `summary.csv`,
`paired_method_differences.csv`, `transfer_changes.csv`, and
`paired_transfer_interactions.csv`, plus six-panel figures at each milestone.
We average episodes within each training seed and weight command cases equally.
We bootstrap the five matched **training seeds**, not the 64 correlated trials,
using 2,000 resamples. With only five seeds, intervals remain exploratory.

Transfer changes are `cross-simulator - source-simulator` for each policy.
The interaction is `(SEM cross - SEM source) - (baseline cross - baseline source)`.
Positive is favorable for tracking scores/duration; negative is favorable for
falls/RMSE. Interpret transfer changes alongside absolute target performance:
a smaller loss from a weaker starting policy is not necessarily better walking.

These choices follow seed-level uncertainty reporting and transparent evaluation
principles discussed by [Agarwal et al. (2021)](https://arxiv.org/abs/2108.13264).
The fall thresholds and command suite are explicit choices for this case study,
not a claim that a universal humanoid evaluation standard exists.
