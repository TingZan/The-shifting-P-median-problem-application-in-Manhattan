#!/bin/bash
# Windows PC, branch windows-runs: 3^3 full factorial of ESTDH-S, ESTDH-T and
# ESTDH-TS under full availability with relocation penalty 0.1
# (ESTDH_factorial_three_methods.py). WORKERS processes share the 81
# (method, run) jobs, each with THREADS Gurobi threads. Finished runs are
# skipped, so after an interruption simply start this script again.
# Progress is committed and pushed every PUSH_EVERY seconds and at the end.
cd "$(dirname "$0")"
OUT="39 Factorial full availability penalty=0.1"
WORKERS=4
THREADS=4
PUSH_EVERY=7200
PY="/c/Program Files/Python312/python.exe"
LOGS="$OUT/worker_logs"
mkdir -p "$LOGS"
rm -rf "$OUT/.claims"            # no worker is running at this point
LOG="$LOGS/launcher.log"

done_runs() { ls "$OUT"/*/*/estdh_replication_summary.csv 2>/dev/null | wc -l; }
push() {   # progress checkpoint; the original runs committed the results here
  echo "[launcher] $1" >> "$LOG"
}
alive() { for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }

echo "[launcher] start $(date), $WORKERS workers x $THREADS threads, $(done_runs)/81 runs done" >> "$LOG"
pids=()
for k in $(seq 1 $WORKERS); do
  "$PY" -u ESTDH_factorial_three_methods.py worker --threads $THREADS \
    >> "$LOGS/worker_$k.log" 2>&1 &
  pids+=($!)
done

last=$(date +%s)
while alive; do
  sleep 60
  if (( $(date +%s) - last >= PUSH_EVERY )); then
    push "Factorial progress (Windows PC): $(done_runs)/81 runs done" >> "$LOG" 2>&1
    last=$(date +%s)
  fi
done
wait

"$PY" -u ESTDH_factorial_three_methods.py collect >> "$LOG" 2>&1
push "Factorial ESTDH-S/T/TS, full availability, penalty 0.1 (Windows PC): $(done_runs)/81 runs" >> "$LOG" 2>&1
rc=$?
echo "[launcher] done $(date), $(done_runs)/81 runs, push exit $rc" >> "$LOG"
