#!/bin/bash
# Windows PC, worktree this folder:
# case study with the 500 m grid demand nodes, P = 30, 60, 90 (case_study_grid.py).
# WORKERS processes share the 240 jobs, each with THREADS Gurobi threads
# (four runs at a time, four threads each, as in the paper); finished
# configurations are skipped, so after an interruption simply start this
# script again.  Nothing is committed or pushed.
cd "$(dirname "$0")"
OUT="41 Case study grid500m qp=300"
WORKERS=4
THREADS=4
PY="/c/Program Files/Python312/python.exe"
LOGS="$OUT/worker_logs"
mkdir -p "$LOGS"
LOG="$LOGS/launcher.log"
rm -rf "$OUT/.claims" "$OUT/.heavy"   # no worker is running at this point

done_jobs() {
  ls "$OUT"/P=*/*/*/m\(p\)=*/config_summary.csv "$OUT"/P=*/*/"Static m(p)=0"/static_summary.csv \
    2>/dev/null | wc -l
}

echo "[launcher] start $(date), $WORKERS workers x $THREADS threads, $(done_jobs)/240 jobs done" >> "$LOG"
for k in $(seq 1 $WORKERS); do
  "$PY" -u case_study_grid.py worker --threads $THREADS >> "$LOGS/worker_$k.log" 2>&1 &
done
wait
"$PY" -u case_study_grid.py collect >> "$LOG" 2>&1
echo "[launcher] done $(date), $(done_jobs)/240 jobs" >> "$LOG"
