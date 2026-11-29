#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src/holosoma"
root="$PWD/logs/nick_overnight"
runs=("$root"/gpu/*_"$SLURM_ARRAY_TASK_ID")
[[ ${#runs[@]} -eq 1 ]]
gpuenv/bin/python scripts/nick_study/export_gait.py "${runs[0]}" "$root/warp_transfer/cma_$SLURM_ARRAY_TASK_ID.onnx"
.venv/bin/python scripts/nick_study/warp_transfer.py
