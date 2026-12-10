#!/usr/bin/env bash
# Prepare and transfer source plus selected checkpoints; no historical output upload.
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
remote=${1:-holosoma-aws}
remote_dir=${2:-holosoma-cmu16831}
if [[ $# -gt 2 || ! $remote_dir =~ ^[a-zA-Z0-9_./-]+$ || $remote_dir == -* ]]; then echo 'Usage: bash scripts/upload_sim2sim.sh [SSH_ALIAS] [REMOTE_RELATIVE_DIRECTORY]' >&2; exit 2; fi
bash "$repo_dir/scripts/prepare_sim2sim.sh"
ssh "$remote" "mkdir -p '$remote_dir/sim2sim-inputs'"
rsync -az --partial --exclude='/logs/' --exclude='/logs_eval/' --exclude='/aws-results/' --exclude='/results/' --exclude='/videos/' --exclude='/sim2sim-inputs/' --exclude='__pycache__/' --exclude='.cache/' --exclude='.venv*/' --exclude='.DS_Store' "$repo_dir/" "$remote:$remote_dir/"
rsync -az --partial "$repo_dir/sim2sim-inputs/" "$remote:$remote_dir/sim2sim-inputs/"
