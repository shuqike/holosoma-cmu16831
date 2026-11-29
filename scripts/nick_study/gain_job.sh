#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MENAGERIE_DIR="$PWD/logs/nick_cma/mujoco_menagerie"
labels=(nominal_{11,22,33} varying_gain_{11,22,33})
export GAIT_LABEL="${labels[$SLURM_ARRAY_TASK_ID]}"
.venv/bin/python scripts/nick_study/gain_transfer.py
