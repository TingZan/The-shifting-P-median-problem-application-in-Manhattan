# -*- coding: utf-8 -*-
"""
3^3 full-factorial replication analysis (P x q_p x m_p) of the three
decomposition heuristics under FULL availability, with the case-study
relocation penalty:

  S   ESTDH-S   ESTDH-exogeous.py       spatial only (5 zones, full horizon)
  T   ESTDH-T   ESTDH_T_Exogeous.py     temporal only (rolling horizon, o=v=4)
  TS  ESTDH-TS  estdh_ts_exogenous.py   spatial + temporal (5 zones, o=v=4)

Every DOE run is solved the way the case-study penalty sweeps solve it
(ESTDH_penalty_sweep.py, ESTDH_T_penalty_sweep.py, ESTDH_TS_penalty_sweep.py):
the exact relocation minimization is skipped (minimize_relocations=False)
and every zone / window minimizes
    response time + RELOCATION_PENALTY * relocations.
The committed plan is then fixed and evaluated on exactly 100 Poisson
demand days under the global nearest-available dispatch rule, as in
ESTDH_T_Replication.py, whose simulation / convergence / plotting helpers
are reused unchanged. The same seed gives every run of every method the
same 100 demand days (common random numbers).

Output layout (OUT_ROOT next to this script)
--------------------------------------------
OUT_ROOT/
    ESTDH-S/  ESTDH-T/  ESTDH-TS/            one subfolder per method
        {Run} {method} m(p)=.. p=.. qp=.. ../   one folder per DOE run:
            estdh_* reports, logs/ (from run_estdh),
            estdh_replication_sweep.csv / _responses.csv / _summary.csv,
            estdh_replication_convergence.png
        {tag}_27runs_100replications_minitab.csv   27 x 100 ResponseTime rows
        {tag}_27runs_summary.csv                    one row per run
        {tag}_anova.csv                             blocked ANOVA (all 27 runs)
    three_methods_27runs_summary.csv          the three summaries stacked
    three_methods_minitab.csv                 the three minitab files stacked
A run whose folder already holds estdh_replication_summary.csv is skipped,
so a method can be stopped and restarted.

Usage
-----
    python ESTDH_factorial_three_methods.py S            # all 27 runs of ESTDH-S
    python ESTDH_factorial_three_methods.py T 19 25      # only runs 19 and 25
    python ESTDH_factorial_three_methods.py TS --threads 4
    python ESTDH_factorial_three_methods.py collect      # all three methods + combined
    python ESTDH_factorial_three_methods.py worker --threads 4
    python ESTDH_factorial_three_methods.py worker MILP --threads 4
MILP is the monolithic benchmark for MILP_RUNS: ESTDH_T_Exogeous.py with
one full-horizon window (o = L), same penalty, MILP_TIME_LIMIT seconds.
The three methods can run as parallel processes (separate folders); each
collects its own method when it ends, `collect` then combines all three.
`worker` processes instead share all 81 jobs (see worker(); started by
run_factorial_windows.sh).
"""
import functools
import importlib.util
import os
import platform
import sys
import time
import traceback

import numpy as np
import pandas as pd
import gurobipy as gp

# ============================ CONFIG ==================================
AVAILABILITY_CSV = "availability_all_ones.csv"   # full availability
RELOCATION_PENALTY = 0.1      # eps, call-minutes per relocation (case study)
MINIMIZE_RELOCATIONS = False  # as in the case-study penalty sweeps
COMMIT_INTERVALS = 4          # o   (T, TS)
LOOKAHEAD_INTERVALS = 4       # v   (T, TS)
SAFEGUARD_EPS = 0.01          # eps of the safeguards (11)   (T, TS)
BORDER_EXTRA_K = 10           # nearest external sites per zone   (S, TS)
ZONE_TIME_LIMIT = None        # s per zone(-window) solve; None = solve to MIP_GAP
MIP_GAP = 0.01
GUROBI_THREADS = 4            # per process; None = Gurobi default (all cores)
RUNS = list(range(1, 28))
R_MAX = 100
TARGET_REL_HW = 0.02
MIN_CONVERGENCE_R = 5
CONVERGENCE_STREAK = 5
SEED = 42
OUT_ROOT = "39 Factorial full availability penalty=0.1"
# Monolithic MILP benchmark (same settings, selected runs of the paper's
# MILP comparison): the single full-horizon window of ESTDH_T_Exogeous.py
# (o = L), solved with a time limit; a time-limited run keeps its incumbent.
MILP_RUNS = [1, 5, 9, 11, 15, 16, 21, 22, 26]
MILP_TIME_LIMIT = 3600
L_INTERVALS = 48
# ======================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
METHODS = {
    # key: (module file, label / subfolder, file tag)
    "S": ("ESTDH-exogeous.py", "ESTDH-S", "estdh_s"),
    "T": ("ESTDH_T_Exogeous.py", "ESTDH-T", "estdh_t"),
    "TS": ("estdh_ts_exogenous.py", "ESTDH-TS", "estdh_ts"),
    "MILP": ("ESTDH_T_Exogeous.py", "Monolithic MILP", "milp"),
}
HEURISTICS = ("S", "T", "TS")
MINITAB_COLUMNS = ["Run", "Replication", "P", "q_total", "q_p", "m_p",
                   "P_level", "q_p_level", "m_p_level", "ResponseTime"]


def _load(filename, name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(SCRIPT_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# DOE levels, simulation, convergence and plotting of the ESTDH-T analysis.
rep = _load("ESTDH_T_Replication.py", "replication_helpers")


def method_dir(method):
    return os.path.join(SCRIPT_DIR, OUT_ROOT, METHODS[method][1])


def method_runs(method):
    return MILP_RUNS if method == "MILP" else list(range(1, 28))


def load_method(method):
    estdh = _load(METHODS[method][0], f"factorial_{method}")
    if method == "MILP":
        # The ESTDH-TS staged solve is ESTDH-T's plus a phase-1 time limit
        # that keeps the incumbent (and reports its gap) instead of raising.
        ts = _load(METHODS["TS"][0], "factorial_MILP_ts_solver")
        estdh._solve_window_lexicographic = functools.partial(
            ts._solve_zone_window_lexicographic, zone_time_limit=MILP_TIME_LIMIT)
    return estdh


def run_folder(method, run):
    """e.g. '27 ESTDH-TS m(p)=12 p=15 qp=300 o=4 v=4 border=10'."""
    P, q_p, m_p = rep.doe_run(run)
    if method == "MILP":
        return os.path.join(method_dir(method),
                            f"{run} MILP m(p)={m_p} p={P} qp={P * q_p}")
    name = f"{run} {METHODS[method][1]} m(p)={m_p} p={P} qp={P * q_p}"
    if method in ("T", "TS"):
        name += f" o={COMMIT_INTERVALS} v={LOOKAHEAD_INTERVALS}"
    if method in ("S", "TS"):
        name += f" border={BORDER_EXTRA_K}"
    return os.path.join(method_dir(method), name)


def solve(estdh, method, P, m_p, nJ):
    """One run_estdh() call with the method's own keywords."""
    kwargs = dict(
        availability_csv=os.path.join(SCRIPT_DIR, AVAILABILITY_CSV),
        bases_csv=f"Manhattan Ambulance Bases_nJ{nJ}.csv",
        distance_csv=f"Manhattan_ambulance_to_demand_theoreticaldistance_nJ{nJ}.csv",
        mip_gap=MIP_GAP, minimize_relocations=MINIMIZE_RELOCATIONS,
        relocation_penalty=RELOCATION_PENALTY)
    if method in ("T", "TS"):
        kwargs.update(commit_intervals=COMMIT_INTERVALS,
                      lookahead_intervals=LOOKAHEAD_INTERVALS,
                      safeguard_eps=SAFEGUARD_EPS, relocation_time_limit=None)
    if method == "MILP":            # o = L: one full-horizon window
        kwargs.update(commit_intervals=L_INTERVALS, lookahead_intervals=0,
                      safeguard_eps=SAFEGUARD_EPS, relocation_time_limit=None)
    if method in ("S", "TS"):
        kwargs.update(border_extra_k=BORDER_EXTRA_K,
                      zone_time_limit=ZONE_TIME_LIMIT)
    result = estdh.run_estdh(P, m_p, **kwargs)

    # The three modules report the same quantities under different keys.
    if method in ("T", "MILP"):
        sol = result["sol"]
        return result, {
            "trajectory": result["trajectory"],
            "MaxMIPGap": sol["max_window_mip_gap"],
            "BestBound": sol["best_bound"] if method == "MILP" else pd.NA,
            "Windows": sol["windows"],
            "SolveRuntime_s": sol["runtime_s"],
            "RelocationsUsed": sol["total_relocations"],
            "ZonalModelObjective": pd.NA,
            "DeferredCallShare": pd.NA,
        }
    sol = result["combined_sol"]
    return result, {
        "trajectory": result["traj_merged"],
        "MaxMIPGap": sol["max_zonal_mip_gap"],
        "BestBound": pd.NA,
        "Windows": sol.get("windows_per_zone", 1),
        "SolveRuntime_s": sol["runtime_s"],
        "RelocationsUsed": sol["total_relocations"],
        "ZonalModelObjective": sol["objective_travel_time"],
        "DeferredCallShare": result["combined_summary"]["deferred_call_share"],
    }


def run_one(estdh, method, run):
    P, q_p, M_P_EACH = rep.doe_run(run)
    nJ = P * q_p
    output_dir = run_folder(method, run)
    os.makedirs(output_dir, exist_ok=True)
    # run_estdh() writes every report to the module's OUTDIR / milp.LOGDIR.
    estdh.OUTDIR = output_dir
    estdh.milp.LOGDIR = os.path.join(output_dir, "logs")
    label = METHODS[method][1]
    print(f"\n######## {label} Run {run}: P={P} q_p={q_p} m_p={M_P_EACH} "
          f"-> {output_dir}", flush=True)

    m_p = [M_P_EACH] * P
    t0 = time.perf_counter()
    result, out = solve(estdh, method, P, m_p, nJ)
    wall = time.perf_counter() - t0

    max_gap = float(out["MaxMIPGap"])
    time_limited = max_gap > MIP_GAP + 1e-6
    if time_limited and method != "MILP":
        raise RuntimeError(f"{label} Run {run} did not reach the MIP gap: "
                           f"max gap={max_gap:.4%}, target={MIP_GAP:.4%}")

    # Fix the committed plan and derive its per-(i, l) travel-time table
    # under the same global dispatch rule as the reported objective.
    lam = result["lam"]
    L = result.get("L") or lam.shape[1]
    site_ids = result["site_ids"]
    tt = estdh.compute_global_tt_table(out["trajectory"], result["gamma"],
                                       result["delta_ff"], site_ids, L)
    check_wtt = float((lam[:, :L] * tt).sum())
    assert abs(check_wtt - result["global_objective"]) < 1e-6, (
        f"travel-time table ({check_wtt:.4f}) does not reproduce the "
        f"global objective ({result['global_objective']:.4f})")

    sweep, observations = rep.select_replications(
        rep.make_simulator(lam, tt, L), R_min=1, R_max=R_MAX,
        target_rel_halfwidth=TARGET_REL_HW, seed=SEED,
        min_convergence_R=MIN_CONVERGENCE_R,
        convergence_streak=CONVERGENCE_STREAK)

    factors = rep.infer_doe_factors(P, len(site_ids), M_P_EACH)
    if factors["Run"] != run:
        raise RuntimeError(f"DOE run {run} labelled as Run {factors['Run']}")
    settings = {
        "Method": label,
        "ESTDHRunID": result["run_id"],
        "AvailabilityFile": AVAILABILITY_CSV,
        "RelocationPenalty": RELOCATION_PENALTY,
        "MinimizeRelocations": MINIMIZE_RELOCATIONS,
        "CommitIntervals": {"T": COMMIT_INTERVALS, "TS": COMMIT_INTERVALS,
                            "MILP": L_INTERVALS}.get(method, pd.NA),
        "LookaheadIntervals": {"T": LOOKAHEAD_INTERVALS, "TS": LOOKAHEAD_INTERVALS,
                               "MILP": 0}.get(method, pd.NA),
        "SafeguardEps": SAFEGUARD_EPS if method in ("T", "TS") else pd.NA,
        "BorderExtraK": BORDER_EXTRA_K if method in ("S", "TS") else pd.NA,
        "BaseSeed": SEED,
    }
    responses = pd.DataFrame({
        "Run": factors["Run"],
        "Replication": observations["Replication"],
        **{k: factors[k] for k in MINITAB_COLUMNS[2:-1]},
        "ResponseTime": observations["ResponseTime"],
        "SimulatedCalls": observations["SimulatedCalls"],
        "SimulatedWeightedTravelTime": observations["SimulatedWeightedTravelTime"],
        **settings,
    })

    R_star = sweep.attrs["R_star"]
    final = sweep.iloc[-1]
    summary = pd.DataFrame([{
        **factors,
        **settings,
        "Windows": out["Windows"],
        "GurobiThreads": GUROBI_THREADS if GUROBI_THREADS is not None else "default",
        "Machine": f"{platform.node()} ({platform.processor()})",
        "Objective": result["global_objective"],
        "AvgResponseTime": result["global_avg_response_min"],
        "ZonalModelObjective": out["ZonalModelObjective"],
        "DeferredCallShare": out["DeferredCallShare"],
        "SolveRuntime_s": out["SolveRuntime_s"],
        "WallTime_s": wall,
        "RelocationsBudget": sum(m_p),
        "RelocationsUsed": out["RelocationsUsed"],
        "OptimizationMIPGapTarget": MIP_GAP,
        "MaxMIPGap": max_gap,
        "BestBound": out["BestBound"],
        "TimeLimited": time_limited,
        "ZoneTimeLimit_s": (MILP_TIME_LIMIT if method == "MILP" else
                            ZONE_TIME_LIMIT if ZONE_TIME_LIMIT is not None else "none"),
        "ReplicationsGenerated": R_MAX,
        "RelativeHalfwidthTarget": TARGET_REL_HW,
        "FirstPrecisionTargetMetR": sweep.attrs["first_target_R"] or pd.NA,
        "ConvergenceReplication": R_star if R_star is not None else pd.NA,
        "ReplicationConvergedByRMax": R_star is not None,
        "FinalMeanResponseTime": float(final["mean"]),
        "FinalCI95Halfwidth": float(final["halfwidth"]),
        "FinalRelativeHalfwidthPct": float(final["rel_halfwidth_pct"]),
    }])

    sweep.to_csv(os.path.join(output_dir, "estdh_replication_sweep.csv"), index=False)
    responses.to_csv(os.path.join(output_dir, "estdh_replication_responses.csv"),
                     index=False)
    rep.plot_convergence(
        sweep, os.path.join(output_dir, "estdh_replication_convergence.png"),
        title=(f"{label} replication convergence (Run {run}, P={P}, "
               f"q_p={q_p}, m={M_P_EACH}, penalty={RELOCATION_PENALTY:g})"))
    # Written last, in one step: its presence marks the run as complete.
    summary_path = os.path.join(output_dir, "estdh_replication_summary.csv")
    summary.to_csv(summary_path + ".tmp", index=False)
    os.replace(summary_path + ".tmp", summary_path)
    print(f"[factorial] {label} Run {run}: avg response "
          f"{result['global_avg_response_min']:.3f} min, simulated mean "
          f"{final['mean']:.3f} +/- {final['halfwidth']:.3f}, relocations "
          f"{out['RelocationsUsed']}/{sum(m_p)}, solve {out['SolveRuntime_s']:.1f}s, "
          f"wall {wall:.1f}s, max gap {max_gap:.3%}", flush=True)


def anova_table(minitab):
    """Blocked full-factorial ANOVA of ResponseTime (Replication block +
    P * q_p * m_p), as in ESTDH_T_Replication.collect_full_factorial()."""
    from statsmodels.formula.api import ols
    from statsmodels.stats.anova import anova_lm
    fit = ols("ResponseTime ~ C(Replication) + C(P) * C(q_p) * C(m_p)",
              data=minitab).fit()
    anova = anova_lm(fit, typ=1)
    anova.index = [name.replace("C(", "").replace(")", "").replace(":", " x ")
                   .replace("Residual", "Error") for name in anova.index]
    anova = anova.rename(columns={"df": "DF", "sum_sq": "Adj SS",
                                  "mean_sq": "Adj MS", "F": "F value",
                                  "PR(>F)": "p value"})
    anova.loc["Total"] = [anova["DF"].sum(), anova["Adj SS"].sum(),
                          np.nan, np.nan, np.nan]
    anova.index.name = "Source"
    return anova


def collect(method):
    """Combine one method's finished runs; ANOVA once all 27 are done."""
    _, label, tag = METHODS[method]
    runs = method_runs(method)
    responses, summaries, missing = [], [], []
    for run in runs:
        folder = run_folder(method, run)
        r = os.path.join(folder, "estdh_replication_responses.csv")
        s = os.path.join(folder, "estdh_replication_summary.csv")
        if os.path.isfile(r) and os.path.isfile(s):
            responses.append(pd.read_csv(r))
            summaries.append(pd.read_csv(s))
        else:
            missing.append(run)
    if not responses:
        print(f"[collect] {label}: no finished runs yet")
        return None, None
    if missing:
        print(f"[collect] {label}: runs {missing} not finished yet")
    out = method_dir(method)
    minitab = (pd.concat(responses, ignore_index=True)[MINITAB_COLUMNS]
               .sort_values(["Run", "Replication"]))
    minitab.to_csv(os.path.join(out, f"{tag}_{len(runs)}runs_100replications_minitab.csv"),
                   index=False)
    summary = pd.concat(summaries, ignore_index=True).sort_values("Run")
    summary.to_csv(os.path.join(out, f"{tag}_{len(runs)}runs_summary.csv"), index=False)
    print(f"[collect] {label}: {len(summaries)} runs -> {out}")
    if not missing and method in HEURISTICS:     # ANOVA needs all 27 runs
        anova = anova_table(minitab)
        anova.to_csv(os.path.join(out, f"{tag}_anova.csv"))
        print(f"[collect] {label} blocked ANOVA:")
        print(anova.round(4).to_string())
    minitab.insert(0, "Method", label)
    return minitab, summary


def collect_all():
    minitabs, summaries = [], []
    for method in METHODS:
        if os.path.isdir(method_dir(method)):
            minitab, summary = collect(method)
            if summary is not None and method in HEURISTICS:
                minitabs.append(minitab)
                summaries.append(summary)
    if summaries:
        root = os.path.join(SCRIPT_DIR, OUT_ROOT)
        pd.concat(summaries, ignore_index=True).to_csv(
            os.path.join(root, "three_methods_27runs_summary.csv"), index=False)
        pd.concat(minitabs, ignore_index=True).to_csv(
            os.path.join(root, "three_methods_minitab.csv"), index=False)
        print(f"[collect] combined files -> {root}")


def is_done(method, run):
    return os.path.isfile(os.path.join(run_folder(method, run),
                                       "estdh_replication_summary.csv"))


def worker(methods=("T", "TS", "S")):
    """One of several parallel processes sharing the (method, run) jobs of
    `methods` (all 81 heuristic jobs by default). A job is claimed by
    creating its claim file exclusively, so no two workers solve the same
    run. Methods in the given order and every method from its last run
    down, i.e. roughly the longest jobs first."""
    claims = os.path.join(SCRIPT_DIR, OUT_ROOT, ".claims")
    os.makedirs(claims, exist_ok=True)
    jobs = [(m, r) for m in methods for r in reversed(method_runs(m))]
    modules, failed = {}, []
    for method, run in jobs:
        if is_done(method, run):
            continue
        try:
            fd = os.open(os.path.join(claims, f"{method}_{run}"),
                         os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue                  # another worker has it
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        if method not in modules:
            os.makedirs(method_dir(method), exist_ok=True)
            modules[method] = load_method(method)
        try:
            run_one(modules[method], method, run)
        except Exception:
            failed.append((method, run))
            print(f"[error] {METHODS[method][1]} Run {run} failed:")
            traceback.print_exc()
            continue
        try:
            collect(method)           # progress files; all-27 ANOVA when complete
        except Exception:
            traceback.print_exc()
    if failed:
        print(f"[error] failed jobs: {failed}")
        sys.exit(1)


def main(argv):
    global GUROBI_THREADS
    if "--threads" in argv:
        i = argv.index("--threads")
        GUROBI_THREADS = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if not argv or argv[0] not in list(METHODS) + ["collect", "worker"]:
        raise SystemExit(__doc__)
    if argv[0] == "collect":
        collect_all()
        return
    if argv[0] == "worker":
        if GUROBI_THREADS is not None:
            gp.setParam("Threads", GUROBI_THREADS)
        worker(("MILP",) if argv[1:] == ["MILP"] else ("T", "TS", "S"))
        return
    method, runs = argv[0], [int(a) for a in argv[1:]] or method_runs(argv[0])
    if GUROBI_THREADS is not None:
        # Default environment: every model created afterwards inherits it.
        gp.setParam("Threads", GUROBI_THREADS)
    os.makedirs(method_dir(method), exist_ok=True)
    estdh = load_method(method)

    failed = []
    for run in runs:
        if is_done(method, run):
            print(f"[factorial] {METHODS[method][1]} Run {run} already done, skipped")
            continue
        try:
            run_one(estdh, method, run)
        except Exception:
            failed.append(run)
            print(f"[error] {METHODS[method][1]} Run {run} failed:")
            traceback.print_exc()
    # Only this method's files: the other methods may run in parallel
    # processes; `collect` combines all three once they are done.
    collect(method)
    if failed:
        print(f"[error] {METHODS[method][1]} failed runs: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
