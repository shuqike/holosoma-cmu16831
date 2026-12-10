#!/usr/bin/env bash
# Shared logging and argument handling for the pilot/full entry points.
sim2sim_workflow() {
  local stage=$1
  shift
  local repo_dir root argument next_root=false status_only=false
  repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
  root="$repo_dir/logs/sim2sim"
  for argument in "$@"; do
    if [[ $next_root == true ]]; then root=$argument; next_root=false; continue; fi
    case "$argument" in
      --output-root) next_root=true ;;
      --output-root=*) root=${argument#--output-root=} ;;
      --status) status_only=true ;;
    esac
  done
  cd "$repo_dir"
  mkdir -p "$root/controllers"
  local log_file="$root/controllers/${stage}_$(date -u +%Y%m%dT%H%M%SZ).log"
  exec > >(tee -a "$log_file") 2>&1
  echo "Workflow: $stage; controller log: $log_file"
  python3 "$repo_dir/scripts/run_sim2sim.py" run --stage "$stage" "$@"
  if [[ $status_only == false ]]; then
    bash "$repo_dir/scripts/analyze_sim2sim.sh" --root "$root" --stage "$stage"
  fi
}
