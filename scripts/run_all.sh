#!/usr/bin/env bash
# Run every experiment queue of the paper in order (one job at a time), then score the out-of-year runs.
# Idempotent and resumable: finished jobs are skipped, an interrupted run continues from its last epoch, so after a
# crash or reboot simply run this script again. Logs: results/logs/ (or $AQ_RESULTS/logs).
# usage: bash scripts/run_all.sh [queue names...]   (default: T01 T2 T3 T4)
# Several workers may run this at once (job locks prevent duplicates): WORKER=B POST=0 bash scripts/run_all.sh
# (POST=0: this worker skips the final evaluation and sensitivity steps, which one worker runs).
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$(command -v python)}"
QUEUES=("$@"); [ ${#QUEUES[@]} -eq 0 ] && QUEUES=(T01 T2 T3 T4)
WORKER="${WORKER:-A}"; POST="${POST:-1}"
RES="${AQ_RESULTS:-results}"; LOGS="$RES/logs"
mkdir -p "$LOGS"
echo $$ > "$LOGS/run_all_${WORKER}.pid"   # scripts/stop_all.sh stops this chain by its PID
for q in "${QUEUES[@]}"; do
  echo "[$(date -Is)] queue $q"
  "$PY" -u -m aq.queue "configs/queues/$q.txt" --worker-id "$WORKER" >> "$LOGS/queue_${q}_${WORKER}.out" 2>&1
done
[ "$POST" = 1 ] || { echo "[$(date -Is)] worker $WORKER done (POST=0)"; exit 0; }
echo "[$(date -Is)] out-of-year evaluation"
"$PY" -u -m aq.evaluate --all >> "$LOGS/evaluate_oyear.log" 2>&1
echo "[$(date -Is)] weather-input sensitivity (month-CV image+weather S0 runs)"
runs=(); for d in "$RES"/runs/*__s0+w__month6__fold[1-6]; do [ -f "$d/metrics.json" ] && runs+=("$d"); done
[ ${#runs[@]} -gt 0 ] && "$PY" -u -m aq.sensitivity --runs "${runs[@]}" >> "$LOGS/sensitivity.log" 2>&1
echo "[$(date -Is)] done"
