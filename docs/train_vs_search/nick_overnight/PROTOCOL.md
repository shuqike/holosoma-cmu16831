# Running the Nick G1 experiments

Run from the root of branch `Nick`. The recorded computations used the private copy at `babel:~/holosoma-nick-stiffness-20261127`. A fresh working directory keeps new Slurm IDs and artifacts distinct from these retained runs. The launchers below assume Bash, Slurm, and the names `.venv` (native CPU) and `gpuenv` (Warp) for the project's two Python environments.

## Inputs and environments

- The target XML is `src/holosoma/holosoma/data/robots/g1/scenes/scene_g1_29dof_wbt_plane.xml` with its included mesh directory. The released reference policy is `src/holosoma_inference/holosoma_inference/models/loco/g1_29dof/fastsac_g1_29dof.onnx`.
- The earlier six 15-parameter policies are versioned in `docs/train_vs_search/nick_stiffness/controllers`. Place the Menagerie checkout containing `unitree_g1/scene.xml` at `logs/nick_cma/mujoco_menagerie`, revision `79a68d43c43bf2a2b281495be4c0fe7759506db2`. [Earlier setup and training](../nick_stiffness/README.md).
- The team-provided Isaac Gym artifacts live under `logs/frozen_comparison/budget_1800s/*_{baseline,sem}_seed{1..5}/`. Each folder supplies `model_0010000.onnx` and `holosoma_config.yaml`. The individual artifact hashes are in `deployment.csv`. Their training code is on `origin/experiment/fastsac+sem`. Their private weights are a separate input to these CPU experiments. The new three-seed GPU experiment trains its own weights.
- The Babel native environment used Python 3.12.13, MuJoCo 3.10.0, ONNX Runtime 1.32.0, NumPy 1.26.4, pandas 2.2.3, Matplotlib 3.10.9, PyYAML, Pillow, imageio-ffmpeg 0.8.2 and python-pptx 1.0.2.
- The Babel GPU environment used Python 3.11.15, Torch 2.6.0+cu124, TensorDict 0.6.2, MuJoCo 3.3.7, warp-lang 1.10.0, mujoco-warp revision `09ec1da`, tyro 1.0.17 and the packages imported by Holosoma's training and export scripts. The branch pins its Warp revision in `scripts/setup_mujoco.sh`. The GPU model was NVIDIA RTX 6000 Ada Generation (48 GB).

## Rebuild the figures from the included results

From the repository root, run `.venv/bin/python scripts/nick_study/figures.py` to plot the matched-budget runs, feedback ablation, online planner and independent retest from the recorded tables.

## Matched training and independent retest

The GPU smoke covers 4,096 environments and 16 FastSAC iterations. Wait for successful smoke completion before submitting the formal array. The array gives each seed one GPU for sequential 900 s FastSAC and 900 s CMA runs, followed by four evaluations.

```bash
mkdir -p logs/nick_overnight
gpu=(--partition=katef --qos=katef_qos --gres=gpu:6000Ada:1 --cpus-per-task=2 --mem=14G)
cpu=(--partition=katef-cpu --cpus-per-task=1 --mem=4G)
out='logs/nick_overnight/%A_%a.log'
smoke=$(sbatch --parsable "${gpu[@]}" -t 00:20:00 -o "$out" scripts/nick_study/gpu_job.sh smoke)
run=$(sbatch --parsable "${gpu[@]}" -t 01:15:00 --dependency="afterok:$smoke" \
  --array=11,22,33 -o "$out" scripts/nick_study/gpu_job.sh)
sbatch "${cpu[@]}" -t 00:10:00 --dependency="afterok:$run" \
  --wrap='gpuenv/bin/python scripts/nick_study/audit_gpu.py'
sbatch "${cpu[@]}" -t 00:15:00 --array=11,22,33 --dependency="aftercorr:$run" \
  -o "$out" scripts/nick_study/warp_transfer.sh
sbatch "${cpu[@]}" -t 00:12:00 --array=11,22,33 --dependency="aftercorr:$run" \
  --wrap='.venv/bin/python scripts/nick_study/calibrate.py --warp-endpoint'
```

Each formal run saves the original training checkpoint and pre-budget ONNX under `logs/nick_overnight/gpu/<job>_<seed>/train/`. The `frozen/` copy retains the policy and observation normalizer and removes saved environment curriculum state for evaluation. The CMA mean and search history are under `cma/`. The GPU audit checks the deadlines, controller identity, sample counts, evaluation horizon, fixed commands and finite primary metrics. It collects deployable models, checkpoints and configurations under `logs/nick_overnight/models/seed_<seed>/`. The exported CMA gait has 24 parameters and is checked against the training implementation on randomized observations.

## Native CPU studies

Use one CPU per single-policy test and 24 CPUs per target CMA optimization. The selected calibration gain must exist before running the gain-control, online or steering arrays. The optional smoke loops over the released actor, a standing controller, one actor per architecture and a searched gait.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MENAGERIE_DIR="$PWD/logs/nick_cma/mujoco_menagerie"
cpu=(--partition=katef-cpu --cpus-per-task=1 --mem=3G -t 00:20:00)
out='logs/nick_overnight/%A_%a.log'
smoke=$(sbatch --parsable "${cpu[@]}" -o "$out" scripts/nick_study/cpu_job.sh smoke)
sbatch "${cpu[@]}" --array=0-17 --dependency="afterok:$smoke" -o "$out" scripts/nick_study/cpu_job.sh
sbatch "${cpu[@]}" --array=0-5 -o "$out" scripts/nick_study/gain_job.sh
sbatch -p katef-cpu -c 24 --mem=8G -t 00:30:00 --array=0-5 -o "$out" \
  --wrap='.venv/bin/python scripts/nick_study/target_search.py'
cal=$(sbatch --parsable "${cpu[@]}" --array=0-9 -o "$out" \
  --wrap='.venv/bin/python scripts/nick_study/calibrate.py')
for script in calibration_control steering; do
  sbatch "${cpu[@]}" --array=0-9 --dependency="afterok:$cal" -o "$out" \
    --wrap=".venv/bin/python scripts/nick_study/$script.py"
done
sbatch "${cpu[@]}" --array=1-5 --dependency="afterok:$cal" -o "$out" \
  --wrap='.venv/bin/python scripts/nick_study/online.py'
```

After the arrays and the GPU audit finish, run the analysis in a CPU allocation. The three videos replay the saved trajectories of the first specified reset in their respective tests. Rendering on Babel used headless EGL.

```bash
.venv/bin/python scripts/nick_study/summarize.py
.venv/bin/python scripts/nick_study/figures.py
MUJOCO_GL=egl .venv/bin/python scripts/nick_study/demo.py transfer
MUJOCO_GL=egl .venv/bin/python scripts/nick_study/demo.py calibration
MUJOCO_GL=egl .venv/bin/python scripts/nick_study/demo.py fresh
```

## Execution record

| Babel Slurm job | Output |
|---|---|
| 11303116, 11303117 | Earlier smoke and three-seed CPU stiffness search |
| 11304709, 11304710 | Deployment smoke and 1,080 target evaluations |
| 11304742 | 300 pose/servo/source checks |
| 11304785 | 17,280 candidate episodes and 240 held-out target-adaptation evaluations |
| 11304790, 11304876 | Two 10 s H.264 videos, 250 frames at 25 fps each |
| 11304821, 11304875 | 400 calibration episodes, 1,800 main tests and 1,600 gain-control tests |
| 11304849 | 400 online-planning comparison episodes |
| 11304976, 11305027 | 1,600 four-arm pilot episodes, then 2,400 factorial episodes, including work and path RMS |
| 11304778, 11304814 | GPU smoke and three paired GPU training/search runs |
| 11305079, 11305080 | Gait export smoke and 900 independent CPU retest episodes |
| 11305207 | Side-by-side replay of the three newly trained/transferred controller conditions on a prespecified reset |
| 11305285 | Recalibration of the three frozen Warp actors, 120 tuning episodes and 720 held-out walks |
| 11305023, 11305051, 11305137 | GPU audit, CPU audit and figure generation |

Each policy seed is the unit used to describe between-training variability. Episodes that share a training seed, initial state or intervention are paired observations. Counts across test batteries include deliberate control repetitions.
