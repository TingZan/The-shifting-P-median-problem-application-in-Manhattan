#!/bin/bash
# Local-search improvement of the exogenous static benchmarks (3 seeds x 1 h
# in parallel per fleet size, best kept), then the analysis.
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
SP="."
R="41 Case study grid500m qp=300"
LOG="$R/worker_logs/ils_chain.log"
mkdir -p "$R/worker_logs"
SECS=3600

run_ils () {   # P start_csv
  local P=$1 START=$2
  local D="$R/P=$P/exogenous availability/Static m(p)=0"
  mkdir -p "$D/logs"
  for s in 1 2 3; do
    "$PY" "$SP/static_ils.py" $P exogenous "$START" "$D/logs/ils_seed$s.csv" $SECS $((s + 10)) \
       > "$D/logs/static_ils_seed$s.log" 2>&1 &
  done
  wait
  # keep the best of the seeds and of an earlier ILS result
  "$PY" - "$D" <<'EOF'
import sys, os, re, shutil, glob
d = sys.argv[1]
cands = []
for log in glob.glob(os.path.join(d, "logs", "static_ils_seed*.log")):
    m = re.findall(r"^final ([0-9.]+)", open(log).read(), re.M)
    if m:
        cands.append((float(m[-1]), log.replace("static_ils_seed", "ils_seed").replace(".log", ".csv")))
old = os.path.join(d, "logs", "static_ils_previous.txt")
best = min(cands)
cur = os.path.join(d, "static_ils_trajectory.csv")
prev = float(open(old).read()) if os.path.isfile(old) else float("inf")
if best[0] < prev:
    shutil.copy(best[1], cur)
    open(old, "w").write(str(best[0]))
print("seeds", sorted(c[0] for c in cands), "kept", min(best[0], prev))
EOF
}

echo "$(date) start (3 seeds x ${SECS}s)" >> "$LOG"
D30="$R/P=30/exogenous availability/Static m(p)=0"
mkdir -p "$D30/logs"
echo 14594.1779 > "$D30/logs/static_ils_previous.txt"
echo "$(date) P=30: $(run_ils 30 "$D30/static_ils_trajectory.csv")" >> "$LOG"
for P in 60 90; do
  D="$R/P=$P/exogenous availability/Static m(p)=0"
  while [ ! -f "$D/static_summary.csv" ]; do sleep 120; done
  sleep 30
  echo "$(date) P=$P: $(run_ils $P "$D/static_trajectory.csv")" >> "$LOG"
done
"$PY" case_study_grid_analysis.py > "$R/analysis/analysis_run.log" 2>&1
echo "$(date) analysis done" >> "$LOG"
