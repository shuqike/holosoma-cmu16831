#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
models=(released stand baseline_{1..5} sem_{1..5} nominal_{11,22,33} varying_gain_{11,22,33})
if [[ "${1:-}" == smoke ]]; then
    for label in released stand baseline_1 sem_1 nominal_11; do
        .venv/bin/python scripts/nick_study/deployment.py "$label" --smoke
    done
else
    .venv/bin/python scripts/nick_study/deployment.py "${models[$SLURM_ARRAY_TASK_ID]}"
fi
