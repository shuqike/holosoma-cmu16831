#!/usr/bin/env bash
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec bash "$repo_dir/scripts/sync_ec2_results.sh" --remote-dir holosoma-cmu16831/logs/sim2sim --local-dir "$repo_dir/aws-results/sim2sim" "$@"
