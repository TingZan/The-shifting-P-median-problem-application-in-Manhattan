# -*- coding: utf-8 -*-
"""
Manhattan case study with the 500 m grid demand nodes (246 nodes),
fleet sizes P = 30, 60, 90.  Windows PC, worktree
this folder.  Adapted from
case_study_p30.py; the design of Section 5 of the paper is repeated for
every fleet size:

  exogenous   first P rows of availability_A2_plus60.csv (new A2 matrix),
              penalties 0, 0.01, 0.1
  full        availability_all_ones_90.csv (A_pl = 1), penalty 0.1
  m_p in {0, 1, 2, 3, 5, 10, 25}; m_p = 0 solved once (penalty 0)
  static benchmark (static_full_day_optimum.py) for both settings

Data: prepare_grid500m_instance.py (lambda, gamma, ArcGIS Online OD matrix,
corrected districts).  The three relocation-penalty sweep scripts and the
static benchmark run unchanged except for P, the availability file, the
penalties and the output folder.  Output layout:

  OUT_ROOT/P=<P>/{exogenous,full} availability/
      ESTDH-T/, ESTDH-S/, ESTDH-TS/   m(p)=.. penalty=../ + sweep_summary.csv
      Static m(p)=0/                  static_summary.csv, static_layout.csv, ...
  OUT_ROOT/zone_availability_check.csv

Several `worker` processes share the jobs through claim files; a finished
configuration is skipped, so the run can be restarted.

    python case_study_grid.py check               # district availability check
    python case_study_grid.py worker --threads 4  # one worker
    python case_study_grid.py collect             # rebuild every sweep_summary.csv
"""
import importlib.util
import ctypes
import os
import sys
import time
import traceback

import pandas as pd
import gurobipy as gp

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================ CONFIG ==================================
FLEETS = [30, 60, 90]
M_P_LEVELS = [0, 1, 2, 3, 5, 10, 25]
SETTINGS = {
    # key: (subfolder, availability file, penalties)
    "exogenous": ("exogenous availability", "availability_A2_plus60.csv", [0.0, 0.01, 0.1]),
    "full": ("full availability", "availability_all_ones_90.csv", [0.1]),
}
SWEEPS = {
    # key: (sweep script, subfolder)
    "S": ("ESTDH_penalty_sweep.py", "ESTDH-S"),
    "T": ("ESTDH_T_penalty_sweep.py", "ESTDH-T"),
    "TS": ("ESTDH_TS_penalty_sweep.py", "ESTDH-TS"),
}
STATIC_FOLDER = "Static m(p)=0"
GUROBI_THREADS = 4
# Memory guard.  The largest models are the ESTDH-T windows (246 x 300 x 8
# linking rows with one term per available ambulance; already above 12 GB for
# P = 30) and the static benchmarks (246 x 300 x 48 allocation variables).  At most
# MAX_HEAVY of them run at a time, and Gurobi stops with an OUT_OF_MEMORY
# error above MemLimit (GB) instead of exhausting the machine.  A job that
# runs out of memory is retried once by the same worker as the only heavy job
# (all heavy slots held) with the larger SOLO limit.  The slots beyond
# SURE_HEAVY are only taken while the machine has MIN_FREE_GB of free RAM and
# commit (the ESTDH-T runs peaked at about 18 GB each for P <= 60).
MAX_HEAVY = 3
SURE_HEAVY = 2
MIN_FREE_GB = 16      # free commit needed for a 3rd heavy job (ESTDH-T peak ~13 GB)
MEM_LIMIT_GB = {"light": 12, "heavy": 24, "solo": 40}
OUT_ROOT = os.path.join(SCRIPT_DIR, "41 Case study grid500m qp=300")
# ESTDH-T on the 246-node grid (ESTDH_T_Exogeous options).  A window's root
# LP takes ~20 min for P = 60 (window 0: 0.5-1.6 h), so Gurobi gets
# NoRelHeurWork = T_NOREL_WORK (~10 min) to find a good plan before it, and
# phase 1 (1% gap) gets at most T_WINDOW_TIME_LIMIT s (window 0:
# T_FIRST_WINDOW_TIME_LIMIT s, starting from its best no-relocation plan);
# a window stopped by the limit reports its gap.
T_WINDOW_TIME_LIMIT = 3600
T_FIRST_WINDOW_TIME_LIMIT = 10800
T_NOREL_WORK = 300
# ESTDH-S (ESTDH-exogeous options).  A zone's root LP takes ~30 min for
# P = 60, so with the former 1800 s limit phase 1 often ended with a poor
# incumbent.  Each zone now starts from its best no-relocation plan (at most
# S_WARM_TIME_LIMIT s), NoRelHeurWork = S_NOREL_WORK, and phase 1 gets at
# most S_ZONE_TIME_LIMIT s; a zone stopped by the limit reports its gap.
S_ZONE_TIME_LIMIT = 3600
S_WARM_TIME_LIMIT = 900
S_NOREL_WORK = 600
# Static benchmark (static_full_day_optimum.py options).
STATIC_TIME_LIMIT = 10800
STATIC_NOREL_WORK = 1200
# ======================================================================


def _load(filename, name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(SCRIPT_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setting_dir(P, setting):
    return os.path.join(OUT_ROOT, f"P={P}", SETTINGS[setting][0])


def sweep_module(P, setting, method):
    """The unchanged sweep script, pointed at this fleet and setting."""
    _, availability, penalties = SETTINGS[setting]
    mod = _load(SWEEPS[method][0], f"sweep_{P}_{setting}_{method}")
    mod.P = P
    mod.M_P_LEVELS = M_P_LEVELS
    # m_p = 0 is filed under penalty 0, so 0 must lead the list
    mod.PENALTIES = sorted(set([0.0] + penalties))
    mod.AVAILABILITY_CSV = availability
    mod.SWEEP_DIR = os.path.join(setting_dir(P, setting), SWEEPS[method][1])
    os.makedirs(mod.SWEEP_DIR, exist_ok=True)
    return mod


def jobs():
    """Main results first: penalty 0.1 under exogenous availability, then
    full availability, then the exogenous penalties 0 and 0.01; within a
    block the fleets in increasing size and the longest method (ESTDH-S)
    first; the static optima last."""
    out = []
    blocks = [("exogenous", [0.1]), ("full", [0.1]), ("exogenous", [0.0, 0.01])]
    for setting, penalties in blocks:
        for P in FLEETS:
            for method in ("S", "T", "TS"):
                for m in M_P_LEVELS:
                    if m == 0:
                        if penalties == [0.1]:      # m_p = 0 once, with penalty 0
                            out.append((P, setting, method, 0, 0.0))
                        continue
                    out += [(P, setting, method, m, eps) for eps in penalties]
    out += [(P, setting, "static", 0, 0.0) for P in FLEETS for setting in SETTINGS]
    return out


def job_done(P, setting, method, m, eps):
    if method == "static":
        return os.path.isfile(os.path.join(setting_dir(P, setting), STATIC_FOLDER,
                                           "static_summary.csv"))
    return os.path.isfile(os.path.join(setting_dir(P, setting), SWEEPS[method][1],
                                       f"m(p)={m} penalty={eps:g}",
                                       "config_summary.csv"))


def run_static(P, setting):
    _, availability, _ = SETTINGS[setting]
    st = _load("static_full_day_optimum.py", f"static_{P}_{setting}")
    st.P = P
    st.AVAILABILITY_CSV = availability
    st.OUTDIR = os.path.join(setting_dir(P, setting), STATIC_FOLDER)
    st.OUTPUT_FOLDER = st.OUTDIR
    st.WARM_START = os.path.join(setting_dir(P, setting), SWEEPS["T"][1],
                                 "m(p)=0 penalty=0", "estdh_ambulance_trajectory.csv")
    st.SWEEP_M0 = {f"ESTDH-{k}": os.path.join(setting_dir(P, setting), sub)
                   for k, (_, sub) in SWEEPS.items()}
    # Start from the best m_p = 0 layout of the three methods and allow
    # STATIC_TIME_LIMIT s: the root LP alone takes ~1 h (3.5 M rows).
    st.WARM_STARTS = [os.path.join(setting_dir(P, setting), sub, "m(p)=0 penalty=0",
                                   "estdh_ambulance_trajectory.csv")
                      for _, sub in SWEEPS.values()]
    st.TIME_LIMIT = STATIC_TIME_LIMIT
    st.NOREL_WORK = STATIC_NOREL_WORK
    st.ROOT_METHOD = 2                       # barrier: 16-thread concurrent LP ran out of 40 GB
    print(f"\n######## static m_p=0, P={P}, {setting} availability -> {st.OUTDIR}", flush=True)
    st.main()


def is_heavy(job):
    P, setting, method, m, eps = job
    return method in ("static", "T")


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def _free_gb():
    """Free physical memory and free commit, whichever is smaller (GB)."""
    ms = _MemStatus()
    ms.dwLength = ctypes.sizeof(_MemStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        return 0.0
    return min(ms.ullAvailPhys, ms.ullAvailPageFile) / 2 ** 30


def _take_slots(slots_dir, n):
    """Take n free heavy slots (all or none); returns the slot paths."""
    taken = []
    for k in range(MAX_HEAVY):
        if len(taken) == n:
            break
        if n < MAX_HEAVY and k >= SURE_HEAVY and _free_gb() < MIN_FREE_GB:
            break
        path = os.path.join(slots_dir, f"slot_{k}")
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        taken.append(path)
    if len(taken) < n:
        for path in taken:
            os.remove(path)
        return None
    return taken


def _out_of_memory(exc):
    if isinstance(exc, MemoryError):
        return True
    if isinstance(exc, gp.GurobiError):
        return exc.errno == 10001 or "memory" in str(exc).lower()
    return "out of memory" in str(exc).lower()


def run_job(job, modules):
    P, setting, method, m, eps = job
    if method == "static":
        run_static(P, setting)
        return
    key = (P, setting, method)
    if key not in modules:
        mod = sweep_module(P, setting, method)
        estdh = mod.load_estdh_module()
        if method == "T":
            estdh.PRIMARY_TIME_LIMIT = T_WINDOW_TIME_LIMIT
            estdh.FIRST_WINDOW_TIME_LIMIT = T_FIRST_WINDOW_TIME_LIMIT
            estdh.WINDOW_NOREL_WORK = T_NOREL_WORK
            estdh.NO_MOVE_WARM_START = True
        if method == "S":
            mod.ZONE_TIME_LIMIT = S_ZONE_TIME_LIMIT
            estdh.ZONE_NO_MOVE_WARM_START = True
            estdh.ZONE_WARM_TIME_LIMIT = S_WARM_TIME_LIMIT
            estdh.ZONE_NOREL_WORK = S_NOREL_WORK
        modules[key] = (mod, estdh)
    mod, estdh = modules[key]
    mod.solve_one(estdh, m, eps)
    try:
        mod.write_summary()
    except Exception:                          # a parallel writer; rebuilt by collect
        traceback.print_exc()


def claim_name(job):
    """Claim file of a job.  ESTDH-S jobs carry the suffix _v2 since the
    switch to the S_* settings: workers started earlier (older code) claim
    the plain name, which is blocked for every ESTDH-S job, so they cannot
    run ESTDH-S with the former settings."""
    P, setting, method, m, eps = job
    return f"{P}_{setting}_{method}_{m}_{eps:g}" + ("_v2" if method == "S" else "")


def worker(methods=None):
    claims = os.path.join(OUT_ROOT, ".claims")
    slots_dir = os.path.join(OUT_ROOT, ".heavy")
    os.makedirs(claims, exist_ok=True)
    os.makedirs(slots_dir, exist_ok=True)
    pending = [j for j in jobs() if not job_done(*j)
               and (methods is None or j[2] in methods)]
    solo = []                                  # out-of-memory jobs claimed by this worker
    modules, failed = {}, []
    blocked_since = None
    while pending or solo:
        progressed = False
        for job in solo + list(pending):
            P, setting, method, m, eps = job
            retry = job in solo
            if not retry and job_done(*job):
                pending.remove(job)
                continue
            # a static optimum starts from the ESTDH-T m_p = 0 layout
            if method == "static" and not job_done(P, setting, "T", 0, 0.0):
                continue
            slots = []
            if retry or is_heavy(job):
                slots = _take_slots(slots_dir, MAX_HEAVY if retry else 1)
                if slots is None:              # wait for a free heavy slot
                    continue
            if not retry:
                try:
                    fd = os.open(os.path.join(claims, claim_name(job)),
                                 os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except FileExistsError:
                    pending.remove(job)        # another worker has it
                    for path in slots:
                        os.remove(path)
                    continue
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                pending.remove(job)
            else:
                solo.remove(job)
            progressed = True
            kind = "solo" if retry else ("heavy" if slots else "light")
            gp.setParam("MemLimit", MEM_LIMIT_GB[kind])
            print(f"\n[case] {time.strftime('%Y-%m-%d %H:%M:%S')} start {job} "
                  f"({kind}, MemLimit {MEM_LIMIT_GB[kind]} GB)", flush=True)
            try:
                run_job(job, modules)
            except Exception as exc:
                if _out_of_memory(exc) and not retry:
                    solo.append(job)
                    print(f"[memory] {job} ran out of memory; retried later as the only heavy job")
                else:
                    failed.append(job)
                    print(f"[error] case-study job {job} failed:")
                traceback.print_exc()
            finally:
                for path in slots:
                    os.remove(path)
            break                              # rescan from the top (solo retries first)
        if (pending or solo) and not progressed:   # blocked static or heavy jobs
            # waiting for a heavy slot is normal; give up only if nothing
            # holds a slot (i.e. a static job waits for an ESTDH-T run that
            # never finishes)
            if os.listdir(slots_dir):
                blocked_since = None
            else:
                blocked_since = blocked_since or time.time()
            if blocked_since and time.time() - blocked_since > 12 * 3600:
                print(f"[error] gave up waiting for the ESTDH-T m_p=0 runs: {pending}")
                failed += pending
                break
            time.sleep(60)
        else:
            blocked_since = None
    if failed:
        print(f"[error] failed jobs: {failed}")
        sys.exit(1)


def collect():
    for P in FLEETS:
        for setting in SETTINGS:
            for method in SWEEPS:
                if os.path.isdir(os.path.join(setting_dir(P, setting), SWEEPS[method][1])):
                    sweep_module(P, setting, method).write_summary()


def check():
    """ESTDH-S/-TS assume every district keeps an available ambulance in
    every interval; count the zone-intervals where it does not (b_sl = 1)."""
    estdh = _load("ESTDH-exogeous.py", "estdh_s_check")
    rows = []
    zips, _, _, lam = estdh.milp.load_lambda()
    L = lam.shape[1]
    site_ids, _, _, site_zone = estdh.load_csl_and_zone("Manhattan Ambulance Bases_nJ300.csv")
    N_s, _ = estdh.zone_index_sets(zips, site_ids, site_zone, estdh.load_demand_zone_map())
    for P in FLEETS:
        for folder, availability, _ in SETTINGS.values():
            A = estdh.milp.load_availability(os.path.join(SCRIPT_DIR, availability), P=P, L=L)
            P_s = estdh.allocate_facilities_equity(P, estdh.zone_demand_share(lam, N_s, L))
            assign, b_sl = estdh.assign_ambulances_to_zones(P_s, A, L, lam, N_s)
            for s in sorted(assign):
                avail = [int(sum(A[p, l] for p in assign[s])) for l in range(L)]
                uncovered = [l for l in range(L) if b_sl[s, l] == 1]
                rows.append({
                    "P": P, "setting": folder, "zone": s, "ambulances": len(assign[s]),
                    "min_available_in_an_interval": min(avail),
                    "mean_available": round(sum(avail) / L, 2),
                    "intervals_without_available_ambulance": len(uncovered),
                    "uncovered_expected_calls": round(float(sum(
                        lam[i, l] for i in N_s[s] for l in uncovered)), 3),
                })
    df = pd.DataFrame(rows)
    os.makedirs(OUT_ROOT, exist_ok=True)
    df.to_csv(os.path.join(OUT_ROOT, "zone_availability_check.csv"), index=False)
    print(df.to_string(index=False))


def main(argv):
    global GUROBI_THREADS
    if "--threads" in argv:
        i = argv.index("--threads")
        GUROBI_THREADS = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if argv == ["check"]:
        check()
    elif argv == ["collect"]:
        collect()
    elif argv == ["light_left"]:              # light jobs nobody has claimed yet
        claims = os.path.join(OUT_ROOT, ".claims")
        print(sum(1 for j in jobs() if not is_heavy(j) and not job_done(*j)
                  and not os.path.exists(os.path.join(
                      claims, claim_name(j)))))
    elif argv[:1] == ["worker"]:              # worker [--methods T,static]
        methods = None
        if "--methods" in argv:
            methods = set(argv[argv.index("--methods") + 1].split(","))
        if GUROBI_THREADS is not None:
            gp.setParam("Threads", GUROBI_THREADS)
        worker(methods)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
