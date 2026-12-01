# Timed runs and checkpoint collection

The `timed-milestones-v2` protocol supports configurable simulators, positive
run durations, metric timestamps, and checkpoint intervals. All times are
seconds since training-interpreter launch, including startup and compilation.

## Simulator and environment

| `--simulator` | Setup script | Activation script | Conda environment |
|---|---|---|---|
| `isaacgym` (default) | `scripts/setup_isaacgym.sh` | `scripts/source_isaacgym_setup.sh` | `hsgym` |
| `isaacsim` | `scripts/setup_isaacsim.sh` | `scripts/source_isaacsim_setup.sh` | `hssim` |
| `mjwarp` | `scripts/setup_mujoco.sh` | `scripts/source_mujoco_setup.sh` | `hsmujoco` |

The batch script activates the selected environment. The single-run launcher
requires it to be activated first. Miniconda discovery checks
`~/.holosoma_deps/miniconda3`, then `~/miniconda3`. Set `HOLOSOMA_CONDA_ROOT`
to select another installation or override that order.
The CPU `mujoco` backend is not a supported
parallel-training choice. MuJoCo Warp uses an NVIDIA GPU.

Use the same simulator, dependencies, GPU, task settings, and capture schedule
for both methods. MuJoCo Warp and Isaac Gym are separate experimental
conditions; their physics and throughput are not interchangeable.

Torch/Triton and Warp compilation caches are fresh per run. Asset caches
remain shared. Package versions are recorded in `run.json`. Keep the complete
working environment with the results.

## Checkpoint schedule

`--checkpoint-interval-seconds` defaults to 60: 15 scheduled targets per
15 minutes, or 30 per 30 minutes. The run end is always included. For example,
a 125-second run requests captures at 60, 120, and 125 seconds.

| Interval | Scheduled targets per 15 minutes |
|---|---:|
| 90 seconds | 10 |
| 60 seconds (default) | 15 |
| 50 seconds | 18 |

Each requested metric timestamp also has a pre-target capture, when possible,
and a boundary capture. Coincident scheduled/boundary captures share the same
PT/ONNX files. With default metric marks, the normal total is approximately
16 files per 15 minutes. Additional metric marks add captures. Optional
iteration-based saving uses `--save-interval`; it defaults to zero.

Captures happen at safe iteration boundaries. Startup, compilation, simulation,
and export can delay them. Several targets crossed during a blocking call
share one available policy; no intermediate checkpoints are invented.
Consequently, the requested cadence is not a guarantee of distinct policies.
`timestamps.json` reports actual times, unreached targets, and the number of
unique scheduled checkpoints.

PT and ONNX metadata record `environment_transitions` directly from collected
rollouts. Timestamp records contain the same count. Filenames identify
iteration counters and should not be used as transition counts.

## Metric timestamps

`--timestamps-seconds` selects comparison marks within the budget. The run
end is always added. Defaults are 900 seconds, when in range, plus the end.

| Duration | Custom marks | Effective metric schedule |
|---|---|---|
| 1800 s | omitted | 900, 1800 s |
| 1200 s | 300, 600, 900 | 300, 600, 900, 1200 s |
| 120 s | omitted | 120 s |

Regular logging is every 100 iterations (`--logging-interval`). Within five
seconds before each metric mark (`--timestamp-window-seconds`), each completed
iteration logs available diagnostics. Checkpoint targets do not automatically
add metric comparison marks or dense logging windows.

The pre-target snapshot provides an eligible policy when captured before the
requested time. The boundary snapshot is captured at the first safe boundary
at or after it. Actual capture times, offsets, and eligibility are recorded.
A late boundary/final checkpoint is ineligible for a strict earlier budget.

Intermediate checkpoint/export work consumes the budget. Final export is
cleanup. Stopping is cooperative; `timing.json` reports training time and
actual overrun, while `run.json` includes final save/export/cleanup in process
duration. The configurable iteration ceiling defaults to 2,147,483,647.

## Collect

Run from the repository root on the training instance. Upload the full
checkout, including helper modules and the recorder, before collection.

Inspect a 30-minute MuJoCo Warp plan:

```bash
bash scripts/run_matched_sem_seeds.sh --simulator mjwarp --seconds 1800 --seeds 1 2 3 4 5 --timestamps-seconds 900 1800 --checkpoint-interval-seconds 60 --status
```

Collect the same plan:

```bash
bash scripts/run_matched_sem_seeds.sh --simulator mjwarp --seconds 1800 --seeds 1 2 3 4 5 --timestamps-seconds 900 1800 --checkpoint-interval-seconds 60
```

Order alternates by position in the supplied seed list. Keep that order stable
across retries. Completion checks include simulator, protocol, checkpoint and
metric schedules, logging settings, iteration limit, training source, timing,
transition counts, and required artifacts. Failed attempts are preserved and
restarted from scratch. Replay contents and complete RNG state are not saved.

For a single run, after activating the selected environment:

```bash
python scripts/run_sem_experiment.py --simulator mjwarp --variant sem --seed 1 --seconds 1800 --timestamps-seconds 900 1800 --checkpoint-interval-seconds 60
```

Reduced environment counts, `--no-compile`, and `--smoke-test` mark diagnostic
runs, which are excluded from measured comparisons. Validate both methods
with small uncompiled and compiled checks, then at full environment count,
before collecting matched runs.

Outputs use `logs/sem_experiments/<simulator>/budget_<seconds>s/`.
`--output-root` overrides the study directory. Runs from different collection
protocols or source fingerprints do not satisfy the same completion check.

## Sync

The sync script pulls all simulator and budget folders recursively:

```bash
bash scripts/sync_ec2_results.sh
```

After training finishes, stop the loop and include ONNX exports:

```bash
bash scripts/sync_ec2_results.sh --once
```

On macOS, prefix either command with `caffeinate -is` to prevent sleep.
For a single study, supply matching remote and download paths:

```bash
bash scripts/sync_ec2_results.sh --remote-dir holosoma-cmu16831/logs/sem_experiments/mjwarp/budget_1800s --local-dir aws-results/mjwarp/budget_1800s
```

Use the same paths for the final `--once` pull.

## Plot and inspect checkpoints

```bash
conda activate holosoma-plots && python scripts/plot_sem_comparison.py --simulator mjwarp --budget 1800 --seeds 1 2 3 4 5 --timestamps-seconds 900 1800 --timestamp-max-lag-seconds 5
```

Input is inferred as `aws-results/<simulator>/budget_<budget>s/`; output is
its `comparison/` directory. `--output` overrides the output path. Isaac Gym
also supports `aws-results/budget_<budget>s/`. A unique matching custom study
can be discovered from metadata when the standard directory is absent.
Missing pairs, duplicate successful runs, and incompatible configurations
are rejected. `--exclude-run DIRECTORY_NAME` explicitly excludes an attempt.

`checkpoint_inventory.csv` lists unique manifest-backed captures, their
actual transition counts and times, requested targets, capture types, and
budget eligibility. It includes scheduled, pre-target, and boundary captures;
optional iteration-only checkpoints are not listed. Transition counts absent
from a run's manifest remain blank instead of being inferred from filenames.

`timestamp_checkpoints.csv` describes the captures at each requested metric
mark. `selected_runs.json` records simulator and analysis settings. Other
plots and tables use the [time-weighted analysis](sem_postprocessing.md).
Training curves remain separate from frozen-policy evaluation.

## Verification

In the plotting environment:

```bash
python -m pytest --confcutdir=scripts/tests scripts/tests/test_timed_experiment.py scripts/tests/test_sem_postprocessing.py scripts/tests/test_sem_plotting.py -q
```

In the training environment:

```bash
python -m pytest src/holosoma/holosoma/agents/fast_sac/tests/test_sem.py -q
```

These cover scheduling, delayed/coalesced captures, explicit transition
metadata, simulator identity, result discovery, retries, and postprocessing.
GPU integration checks are required for each simulator and dependency set.
