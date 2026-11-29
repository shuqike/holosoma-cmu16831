# Does stiffness randomization improve a searched G1 gait?

[Stiffness comparison](stiffness.png) · [Per-seed and pooled results](summary.csv) · [All 300 evaluation episodes](episodes.csv) · [Six controllers and search histories](controllers/)

Starting from the same 15-parameter v3 gait, we continued CMA-ES at fixed actuator stiffness or with a stiffness multiplier sampled uniformly from 0.75 to 1.25. The task was straight-line walking at 0.5 m/s for up to 10 seconds on a flat surface. For each of three paired optimizer seeds (11, 22, 33), each arm used 30 generations, 24 candidates per generation, four reset conditions per candidate, initial search sigma 0.15 and slip weight 0.5. Both used the same reset schedule. The randomized arm drew four stiffness values per generation shared by all candidates. The schedule of draws was common across optimizer seeds. Damping scaled with the square root of the multiplier under the original harness convention.

We froze each run's best training candidate. Each of the six policies saw the same ten held-out resets (700001 through 700010) at each of five test gains. Every test gain therefore has three independent searches and thirty evaluations per arm. Distance is net forward displacement before a fall or timeout. Negative values indicate net backward motion. Speed error is averaged over the steps completed before termination. Thin curves show individual searches and thick curves give their equally weighted mean. The common v3 warm start and small number of searches limit generalization.

## Results

| Test stiffness | Fixed training, falls | Randomized training, falls | Fixed training, mean distance | Randomized training, mean distance |
|---|---:|---:|---:|---:|
| 0.50× | 30/30 | 30/30 | 1.00 m | 1.01 m |
| 0.75× | 30/30 | 28/30 | 1.65 m | 3.23 m |
| 1.00× | 0/30 | 1/30 | 4.66 m | 4.40 m |
| 1.25× | 10/30 | 0/30 | 2.97 m | 3.97 m |
| 1.50× | 10/30 | 9/30 | 2.67 m | 1.90 m |

At 1.25×, all ten fixed-training falls came from seed 22. Randomization recovered that seed, while the other two seeds already had zero falls and traveled shorter distances after randomization. At 0.75×, two of three searches gained distance but most episodes still ended in a fall. At 0.50×, every policy fell. At 1.50×, the randomized policy recovered seed 22, while seed 33 newly fell in nine resets. The average fall count at this gain hides substantial seed sensitivity.

## Reproduction

Use Linux and Python with MuJoCo 3.10.0, NumPy 1.26.4 and Matplotlib 3.10.9. We used the [Menagerie Unitree G1](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/unitree_g1) at that pinned revision. The historical v3 controller came from Rozhan's branch at f8edeeb. Both experimental arms used the same model revision. The revision used in the historical v3 training was unrecorded.

Run from the repository root with MENAGERIE_DIR pointing to the pinned Menagerie checkout.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/tvs_harness/stiffness.py --smoke
python scripts/tvs_harness/stiffness.py --generations 30 --seeds 11 22 33
```

The default output is under logs/nick_cma/g30. The smoke test uses a separate directory. The local XML-load and compiled-model-copy smoke runs and the Babel smoke run produced identical episode CSVs (SHA-256 5de80cef483fbb27dd14e77d47199ded0ade9929833c8f71290fa66e73fd145f). Babel job 11303116 ran the remote smoke. CPU array 11303117 on babel-z9-16 ran the three formal seeds in 4 minutes 30 seconds, 4 minutes 9 seconds and 4 minutes 27 seconds, respectively, including evaluation. Each task received 24 CPUs and all jobs exited successfully.
