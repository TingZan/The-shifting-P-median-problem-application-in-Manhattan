# -*- coding: utf-8 -*-
"""
ESTDH_T relocation-penalty sweep (P = 90, availability_A_plus60.csv).

For every relocation budget m_p in M_P_LEVELS and every penalty eps in
PENALTIES, solve ESTDH_T_Exogeous.run_estdh() once with phase 2 skipped
(minimize_relocations=False) and phase 1 minimizing
    response time + eps * relocations,
and record the committed plan's average response time (global
nearest-available dispatch, the run's reported objective) and the number
of relocations used. No replication / simulation.

m_p = 0 allows no relocation, so eps has no effect there; it is solved once
(eps = 0) and reused for every eps in the summary.

Each configuration gets its own folder under SWEEP_DIR:
    SWEEP_DIR/m(p)={m} penalty={eps}/
        estdh_* reports, estdh_t_run_log.csv, logs/   (from run_estdh)
        config_summary.csv                            one-row result
A configuration whose folder already holds config_summary.csv is
skipped, so the sweep can be stopped and restarted.

    SWEEP_DIR/sweep_summary.csv   one row per (m_p, eps)

Run:  ~/anaconda3_x86/bin/python ESTDH_T_penalty_sweep.py
"""

import importlib.util
import os
import sys
import time
from datetime import datetime

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================ CONFIG ==================================
P = 90
M_P_LEVELS = [0, 1, 2, 3, 5, 10, 25]
PENALTIES = [0.0, 0.01, 0.1, 1.0]
AVAILABILITY_CSV = "availability_A_plus60.csv"
BASES_CSV = "Manhattan Ambulance Bases_nJ300.csv"
DISTANCE_CSV = "Manhattan_ambulance_to_demand_theoreticaldistance_nJ300.csv"
COMMIT_INTERVALS = 4       # o
LOOKAHEAD_INTERVALS = 4    # v
SAFEGUARD_EPS = 0.01
MIP_GAP = 0.01
SWEEP_DIR = os.path.join(SCRIPT_DIR, "30 ESTDH_T penalty sweep p=90 qp=300 o=4 v=4 This is the data for the case study pure temporal decomposition")
# ======================================================================


def config_dir(m, eps):
    return os.path.join(SWEEP_DIR, f"m(p)={m} penalty={eps:g}")


def configs():
    """(m_p, eps) pairs to solve; m_p = 0 only once."""
    out = []
    for m in M_P_LEVELS:
        for eps in (PENALTIES[:1] if m == 0 else PENALTIES):
            out.append((m, eps))
    return out


def load_estdh_module():
    path = os.path.join(SCRIPT_DIR, "ESTDH_T_Exogeous.py")
    spec = importlib.util.spec_from_file_location("estdh_t_sweep", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def solve_one(estdh, m, eps):
    outdir = config_dir(m, eps)
    os.makedirs(outdir, exist_ok=True)
    # run_estdh() writes every report to the module's OUTDIR / milp.LOGDIR.
    estdh.OUTDIR = outdir
    estdh.milp.LOGDIR = os.path.join(outdir, "logs")

    print(f"\n========== m_p={m}  penalty={eps:g}  ->  {outdir}", flush=True)
    t0 = time.perf_counter()
    result = estdh.run_estdh(
        P, [m] * P,
        availability_csv=os.path.join(SCRIPT_DIR, AVAILABILITY_CSV),
        bases_csv=BASES_CSV, distance_csv=DISTANCE_CSV,
        mip_gap=MIP_GAP, commit_intervals=COMMIT_INTERVALS,
        lookahead_intervals=LOOKAHEAD_INTERVALS, safeguard_eps=SAFEGUARD_EPS,
        minimize_relocations=False, relocation_penalty=eps)
    wall = time.perf_counter() - t0
    sol = result["sol"]

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_id": result["run_id"],
        "P": P, "m_p": m, "penalty": eps,
        "relocation_budget_total": P * m,
        "relocations_used": sol["total_relocations"],
        "objective": round(result["global_objective"], 3),
        "avg_response_time_min": round(result["global_avg_response_min"], 4),
        "max_window_mip_gap": round(sol["max_window_mip_gap"], 5),
        "windows_time_limited": sol.get("windows_time_limited", 0),
        "solve_runtime_s": round(sol["runtime_s"], 1),
        "wall_time_s": round(wall, 1),
        "folder": os.path.basename(outdir),
    }
    pd.DataFrame([row]).to_csv(os.path.join(outdir, "config_summary.csv"),
                               index=False)
    print(f"[sweep] m_p={m} penalty={eps:g}: relocations="
          f"{row['relocations_used']}/{P * m}  avg response="
          f"{row['avg_response_time_min']} min  wall={wall / 60:.1f} min",
          flush=True)


def write_summary():
    rows = []
    for m, eps in configs():
        f = os.path.join(config_dir(m, eps), "config_summary.csv")
        if os.path.isfile(f):
            rows.append(pd.read_csv(f))
    if rows:
        df = pd.concat(rows, ignore_index=True)
        df.to_csv(os.path.join(SWEEP_DIR, "sweep_summary.csv"), index=False)
        print(f"[sweep] summary ({len(df)} configs) -> "
              f"{os.path.join(SWEEP_DIR, 'sweep_summary.csv')}", flush=True)


def _acquire_lock():
    """Only one process may write into SWEEP_DIR at a time: a second sweep
    started concurrently would overwrite a configuration's zone/window
    reports while the first is still merging them."""
    lock = os.path.join(SWEEP_DIR, "sweep.lock")
    if os.path.isfile(lock):
        try:
            pid = int(open(lock).read().strip())
            os.kill(pid, 0)          # raises if that process is gone
        except (ValueError, ProcessLookupError, PermissionError, OSError):
            pid = None
        if pid is not None and pid != os.getpid():
            raise SystemExit(f"[sweep] another sweep (pid {pid}) is already "
                             f"writing to {SWEEP_DIR}; not starting a second one")
    with open(lock, "w") as f:
        f.write(str(os.getpid()))
    return lock


def main():
    os.makedirs(SWEEP_DIR, exist_ok=True)
    lock = _acquire_lock()
    estdh = load_estdh_module()
    todo = [(m, eps) for m, eps in configs()
            if not os.path.isfile(os.path.join(config_dir(m, eps),
                                               "config_summary.csv"))]
    print(f"[sweep] {len(configs())} configs, {len(todo)} still to solve: {todo}",
          flush=True)
    for m, eps in todo:
        try:
            solve_one(estdh, m, eps)
        except Exception as exc:  # keep going; the failure is logged
            print(f"[sweep] FAILED m_p={m} penalty={eps:g}: {exc!r}", flush=True)
        write_summary()
    write_summary()
    os.remove(lock)


if __name__ == "__main__":
    sys.exit(main())
