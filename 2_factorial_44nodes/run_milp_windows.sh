#!/bin/bash
# Windows PC, branch windows-runs: monolithic MILP benchmark for the runs of
# the paper's MILP comparison, with the settings of the three-method
# factorial (ESTDH_factorial_three_methods.py, method MILP: full availability,
# penalty 0.1, 1% gap, 3600 s). WORKERS processes share the runs, each with
# THREADS Gurobi threads, as in the factorial; finished runs are skipped.
cd "$(dirname "$0")"
OUT="39 Factorial full availability penalty=0.1"
WORKERS=4
THREADS=4
PY="/c/Program Files/Python312/python.exe"
LOGS="$OUT/worker_logs"
mkdir -p "$LOGS"
rm -f "$OUT/.claims/MILP_"*            # no MILP worker is running at this point
LOG="$LOGS/milp_launcher.log"

done_runs() { ls "$OUT/Monolithic MILP"/*/estdh_replication_summary.csv 2>/dev/null | wc -l; }

echo "[launcher] MILP start $(date), $WORKERS workers x $THREADS threads, $(done_runs)/9 runs done" >> "$LOG"
for k in $(seq 1 $WORKERS); do
  "$PY" -u ESTDH_factorial_three_methods.py worker MILP --threads $THREADS \
    >> "$LOGS/milp_worker_$k.log" 2>&1 &
done
wait

echo "[launcher] MILP done $(date), $(done_runs)/9 runs" >> "$LOG"
