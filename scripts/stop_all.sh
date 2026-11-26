#!/usr/bin/env bash
# Pause all experiment work cleanly; resume later with the same scripts/run_all.sh command(s).
# Stops, by PID only (never by name pattern): each chain recorded in results/logs/run_all*.pid first (so no new queue
# starts), then every process below it (queue worker, whose SIGTERM handler stops its training child; the child is
# also tied to the worker with PR_SET_PDEATHSIG), plus any worker listed in results/logs/worker_*.pid.
# A training run in progress keeps its last epoch checkpoint (last.pt) and continues from it on resume.
# usage: bash scripts/stop_all.sh [--dry-run]
set -uo pipefail
cd "$(dirname "$0")/.."
LOGS="${AQ_RESULTS:-results}/logs"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
descendants() { local p; for p in $(ps -o pid= --ppid "$1" 2>/dev/null); do echo "$p"; descendants "$p"; done; }
targets=()
for f in "$LOGS"/run_all*.pid "$LOGS"/worker_*.pid "$LOGS"/queue_*.pid; do
  [ -f "$f" ] || continue
  pid=$(grep -oE '[0-9]+' "$f" | tail -1)
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null || continue
  targets+=("$pid"); targets+=($(descendants "$pid"))
done
[ ${#targets[@]} -eq 0 ] && { echo "nothing running"; exit 0; }
readarray -t targets < <(printf '%s\n' "${targets[@]}" | awk '!seen[$0]++')
for pid in "${targets[@]}"; do ps -o pid=,etime=,args= -p "$pid" 2>/dev/null | cut -c1-140; done
[ $DRY = 1 ] && { echo "dry run: nothing stopped"; exit 0; }
for pid in "${targets[@]}"; do kill -TERM "$pid" 2>/dev/null; done   # chains first (listed first), then workers
for i in $(seq 1 30); do alive=0; for pid in "${targets[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
  [ $alive = 0 ] && break; sleep 1; done
for pid in "${targets[@]}"; do kill -0 "$pid" 2>/dev/null && echo "still alive: $pid"; done
echo "stopped; resume with the same scripts/run_all.sh command(s) (finished jobs are skipped, runs resume from last.pt)"
