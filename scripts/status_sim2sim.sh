#!/usr/bin/env bash
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $(uname -s) == Darwin ]]; then root="$repo_dir/aws-results/sim2sim"; else root="$repo_dir/logs/sim2sim"; fi
exec python3 "$repo_dir/scripts/run_sim2sim.py" run --status --stage full --output-root "$root" "$@"
