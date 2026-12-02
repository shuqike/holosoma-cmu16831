# FastSAC vs PPO on MuJoCo Warp, plus a FastSAC hyperparameter sweep

G1 29-DoF velocity tracking (`exp:g1-29dof-fast-sac` / `exp:g1-29dof`, `simulator:mjwarp`).

- **Code:** branch `mujoco-fix` (b9e5389), with the heightfield-contact-v3 patch.
- **Hardware:** one local RTX 5070 (12 GB) under WSL2.
- **Settings:** 4096 envs, full-scale terrain, pushes on.
- **Budget:** 15 min wall clock **including startup**.

## Files

The three CSVs use the same columns as `results/fastsac_cma_es`, so the folders can be plotted together.

| File | Contents |
|---|---|
| `training_curves.csv` | TensorBoard training log (stochastic policy). FastSAC every 100 iterations, PPO every iteration. |
| `training_wall_time.csv` | Simulator steps at the last logged point within 900 s. |
| `checkpoint_evaluation.csv` | Frozen deterministic eval of every evaluated checkpoint. The last checkpoint within 15 min is labelled `15 min controller`; other rows are labelled `checkpoint at X min`. |
| `plot_results.py` | Plots any folder(s) in this schema. |
| `pipeline/` | The scripts that produced everything: training, eval, analysis and export. |

**Methods** (`method` column), all at `training_seed` 1–5 or 1–3:

- `FastSAC` (5 seeds) and `PPO` (5 seeds).
- `FastSAC (4 updates/step)`, `FastSAC (16 updates/step)`, `FastSAC (lr 1e-4)`, `FastSAC (lr 1e-3)` (3 seeds each). The learning rate is changed for both actor and critic.
- The FastSAC default is 8 updates/step with lr 3e-4.

**Extra columns in `checkpoint_evaluation.csv`:**

- `checkpoint_iteration`
- `checkpoint_wall_clock_s`: checkpoint file time minus run start, including startup.
- `eval_seed`

## Protocol

**Training**
- Runs are stopped with SIGINT at 900 s.
- FastSAC saves every 250 iterations, PPO every 40.
- **FastSAC uses `--algo.config.buffer-size 512`.** The default of 1024 needs about 11.9 GB. On a 12 GB card it silently spills into system memory and runs about 4.5× slower.

**Eval** (`pipeline/frozen_eval.py`, ported from `scripts/evaluate_g1_checkpoint.py`)
- Deterministic actions on the unchanged training task: observation noise, domain randomization and pushes stay on.
- The curriculum is reset to its initial state before each checkpoint.
- Eval seed 31415 for every checkpoint, with resets seeded 31415+1.
- 512 envs, first episode only (max 20 s).

**Score scales** (same as the other folders)
- `*_episode_score` is 50× the 0–1 tracking score, because the per-step sum is divided by 20 s rather than by the step count.
- `*_tracking_reward` is the 0–1 score × reward weight (lin 2.0, yaw 1.5).
- `plot_results.py` divides episode scores by 50 to show the 0–1 score.

## Results (last checkpoint within 15 min, mean ± std over seeds, 0–1 scores)

| Method | Lin | Ang | Falls | Minutes to falls < 10% |
|---|---|---|---|---|
| FastSAC | 0.47 ± 0.01 | 0.87 ± 0.01 | 0% | 7.1 ± 0.9 |
| PPO | 0.35 ± 0.01 | 0.52 ± 0.01 | 8% | 14.8 (4 of 5 seeds) |
| FastSAC, 4 updates/step | 0.46 | 0.85 | 0% | 7.0 |
| FastSAC, 16 updates/step | 0.48 | 0.86 | 0% | 8.8 |
| FastSAC, lr 1e-4 | 0.44 | 0.83 | 0% | 10.0 |
| FastSAC, lr 1e-3 | 0.49 | 0.86 | 0% | 6.6 |

## Plotting

```bash
pip install pandas matplotlib
python results/fastsac_ppo_mjwarp/plot_results.py results/fastsac_ppo_mjwarp --methods FastSAC PPO
python results/fastsac_ppo_mjwarp/plot_results.py results/fastsac_ppo_mjwarp results/fastsac_cma_es --x steps --out /tmp
```

- `--x wall` (default) plots against checkpoint wall clock; `--x steps` plots against simulator steps.
- The script writes `checkpoint_evaluation.png` and `training_curves.png`.
- The PNGs in this folder show all six methods against wall clock.

## Reproducing

Run inside WSL, from `~/exp/mj` with these scripts and `env_mj.sh` pointing at the `mujoco-fix` checkout.

```bash
SEED=1 BUDGET_S=900 bash run_mj.sh fastsac_s1 g1-29dof-fast-sac --algo.config.save-interval 250 --algo.config.buffer-size 512
SEED=1 BUDGET_S=900 bash run_mj.sh ppo_s1 g1-29dof --algo.config.save-interval 40
bash eval_run.sh fastsac_s1
python export_results.py <out_dir>   # writes the three CSVs above
```

`queue.sh` and `queue2.sh` run the full set of runs. The PPO runs come from `queue.sh`; the FastSAC runs come from `queue2.sh`, the buffer-512 rerun.

Checkpoints and configs are in the team Drive folder.
