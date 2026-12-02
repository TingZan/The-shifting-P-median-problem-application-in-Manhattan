# -*- coding: utf-8 -*-
"""
SPMP Optimization Layer (Shifting p-Median Problem) -- Plan A relocation
==========================================================================
Builds and solves the SPMP formulation of the paper draft -- objective (3)
subject to (4)-(12) -- with the two modifications introduced in
Sec. 6.1.4 "The Availability of Ambulances":

  * the linking constraint is availability-weighted (eq:avail-link):
        z_ijl <= sum_p A_pl x_pjl
  * the relocation constraints (7)-(9) are restated over each facility's
    own set of available intervals T_p
    (eq:planA-y1, eq:planA-y2, eq:planA-budget).

Terminology follows the paper: A_pl = 1 iff ambulance p is AVAILABLE
during interval l; A_pl = 0 iff it is UNAVAILABLE (busy for >= 50% of
the interval under the threshold rule of Sec. 6.1.4).

Data inputs:
  1. demand_matrix_ems_only_hourly.csv   -> lambda_il  (44 MODZCTA x 24 h)
  2. gamma_by_type_zipcode_hour.csv      -> gamma_il   (congestion multiplier)
  3. Manhattan_Ambulance_Bases.csv       -> candidate sites J (300 CSLs)
  4. Manhattan_ambulance_to_demand_theoreticaldistance.csv -> delta_ij (ArcGIS)
  5. availability_A.csv                  -> EXOGENOUS A_pl matrix (Sec. 6.1.4);
     this pipeline reads it and never fabricates it

Data files are located automatically: the script searches its own folder,
its immediate subfolders, and its parent folder, and validates the column
schema before accepting a file -- so duplicate/stale copies are skipped.

RELOCATION LINKING -- PLAN A: each facility p is reindexed onto its own
set of available intervals T_p = {l : A_pl = 1}; only CONSECUTIVE
elements of T_p are ever compared, so an unavailable interval never
appears in any relocation constraint -- it can neither consume the
budget m_p nor be reported as a relocation. A movement is counted iff
the facility's base differs between two consecutive AVAILABLE
deployments, regardless of how many unavailable intervals lie between
them. See add_relocation_planA() for the mechanism.

Output (written next to this script):
  run_log.csv             -- one appended row per run: objective, best bound,
                             mip gap, runtime, avg response time, etc. (the
                             (re)location plan itself is in the CSVs below)
  ambulance_trajectory.csv, ambulance_base_trajectory.csv,
  demand_assignments.csv, relocation_ledger.csv,
  avg_travel_time_by_interval.csv -- demand-weighted average travel time
  per interval (hour), i.e. sum_i lambda_il*travel_time_il / sum_i lambda_il

Per-run solver artifacts (written to logs/, one set per optimize() call):
  logs/run_{run_id}_milp.{log,lp,sol,prm}                    -- monolithic MILP
  logs/run_{run_id}_estdh_zone_{s}_window_{h}.{log,lp,sol,prm} -- ESTDH subproblems
  logs/summary_results.csv -- one appended row per solve: run_id, method,
    zone, window, objective, best_bound, mip_gap, runtime, status, sol_count.
  See configure_reproducible_params(), start_gurobi_log(), record_run().
"""

import os
from datetime import datetime
from pyexpat import model
import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

# --- paths: NEVER hand-write these; __file__ is this script's location ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTDIR = SCRIPT_DIR
LOGDIR = os.path.join(OUTDIR, "logs")

# ----------------------------------------------------------------------
# 0. Solver logging / reproducibility -- shared by the monolithic MILP
#    (method="milp") and, once written, the ESTDH subproblems
#    (method="estdh", zone=s, window=h). Adds only logging/parameter
#    plumbing around optimize() -- never touches a model's objective or
#    constraints.
# ----------------------------------------------------------------------
_STATUS_NAMES = {
    GRB.OPTIMAL: "OPTIMAL",
    GRB.INFEASIBLE: "INFEASIBLE",
    GRB.INF_OR_UNBD: "INF_OR_UNBD",
    GRB.UNBOUNDED: "UNBOUNDED",
    GRB.TIME_LIMIT: "TIME_LIMIT",
    GRB.NODE_LIMIT: "NODE_LIMIT",
    GRB.ITERATION_LIMIT: "ITERATION_LIMIT",
    GRB.SOLUTION_LIMIT: "SOLUTION_LIMIT",
    GRB.INTERRUPTED: "INTERRUPTED",
    GRB.SUBOPTIMAL: "SUBOPTIMAL",
    GRB.USER_OBJ_LIMIT: "USER_OBJ_LIMIT",
}


def configure_reproducible_params(mdl, mip_gap=0.01):
    """Fixes the solver parameters that must be identical across every run
    (monolithic MILP or ESTDH subproblem) for the results to replicate."""
   
    mdl.Params.MIPGap = mip_gap
    mdl.Params.Presolve = 1
    mdl.Params.Cuts = 2
    mdl.Params.MIPFocus = 3


def _run_stem(run_id, method, zone="NA", window="NA"):
    method = method.lower()
    if method == "milp":
        return f"run_{run_id}_milp"
    if method == "estdh":
        return f"run_{run_id}_estdh_zone_{zone}_window_{window}"
    raise ValueError(f"unknown method {method!r}; expected 'milp' or 'estdh'")


def start_gurobi_log(mdl, run_id, method, zone="NA", window="NA", log_dir=None):
    """Call BEFORE mdl.optimize(). Points the model's Gurobi log at
    logs/run_{run_id}_milp.log (or ..._estdh_zone_{s}_window_{h}.log) and
    silences console echo -- LogToConsole=0, NOT OutputFlag=0, so the log
    file itself still gets written."""
    log_dir = log_dir or LOGDIR
    os.makedirs(log_dir, exist_ok=True)
    stem = _run_stem(run_id, method, zone, window)
    mdl.Params.LogFile = os.path.join(log_dir, f"{stem}.log")
    mdl.Params.LogToConsole = 0
    return stem


def _safe_attr(mdl, name):
    try:
        return getattr(mdl, name)
    except (AttributeError, gp.GurobiError):
        return None


def record_run(mdl, run_id, method, zone="NA", window="NA", log_dir=None, out=None):
    """Call AFTER mdl.optimize(), for ANY outcome (optimal, time limit, even
    infeasible/no incumbent). Writes the .lp/.sol/.prm artifacts next to the
    .log file and appends one row to logs/summary_results.csv."""
    log_dir = log_dir or LOGDIR
    os.makedirs(log_dir, exist_ok=True)
    stem = _run_stem(run_id, method, zone, window)
    base = os.path.join(log_dir, stem)

    mdl.write(base + ".lp")
    mdl.write(base + ".prm")
    has_incumbent = mdl.SolCount > 0
    if has_incumbent:
        mdl.write(base + ".sol")

    # A staged response/relocation solve ends with a small fixed-placement
    # cleanup model.  Its native Gurobi attributes describe only that last
    # phase, so use the consolidated primary-objective metrics saved by
    # optimize_response_then_min_relocations() when they are present.
    reported_obj = _safe_attr(mdl, "_reported_objective")
    reported_bound = _safe_attr(mdl, "_reported_best_bound")
    reported_gap = _safe_attr(mdl, "_reported_mip_gap")
    reported_runtime = _safe_attr(mdl, "_reported_runtime")
    reported_status = _safe_attr(mdl, "_reported_status")

    row = {
        "run_id": run_id,
        "method": method,
        "zone": zone,
        "window": window,
        "objective": (round(reported_obj, 6) if reported_obj is not None
                      else (round(mdl.ObjVal, 6) if has_incumbent else None)),
        "best_bound": (reported_bound if reported_bound is not None
                       else _safe_attr(mdl, "ObjBound")),
        "mip_gap": (round(reported_gap, 6) if reported_gap is not None
                    else (round(mdl.MIPGap, 6) if has_incumbent else None)),
        "runtime": (round(reported_runtime, 3) if reported_runtime is not None
                    else round(mdl.Runtime, 3)),
        "status": _STATUS_NAMES.get(
            reported_status if reported_status is not None else mdl.Status,
            reported_status if reported_status is not None else mdl.Status),
        "sol_count": mdl.SolCount,
    }
    out = out or os.path.join(log_dir, "summary_results.csv")
    df = pd.DataFrame([row])
    df.to_csv(out, mode="a", header=not os.path.isfile(out), index=False)
    print(f"[out ] run summary logged -> {out}")
    return row

def _search_dirs():
    subs = [os.path.join(SCRIPT_DIR, d) for d in os.listdir(SCRIPT_DIR)
            if os.path.isdir(os.path.join(SCRIPT_DIR, d))]
    return [SCRIPT_DIR] + subs + [os.path.dirname(SCRIPT_DIR)]

def locate_data(filename="availability_A.csv", required_cols=()):
    """Find `filename` in the search dirs; accept only a copy that contains
    all `required_cols`. Reports which copy is used and which are skipped."""
    tried = []
    for d in _search_dirs():
        path = os.path.join(d, filename)
        if not os.path.isfile(path):
            continue
        cols = pd.read_csv(path, nrows=0).columns
        missing = [c for c in required_cols if c not in cols]
        if missing:
            tried.append(f"  skipped {path} (missing columns: {missing})")
            continue
        print(f"[data] {filename} -> {path}")
        return path
    msg = f"No valid copy of '{filename}' found near {SCRIPT_DIR}."
    if tried:
        msg += "\nCopies rejected:\n" + "\n".join(tried)
    raise FileNotFoundError(msg)

# ----------------------------------------------------------------------
# 1. Parameters lambda_il and gamma_il
# ----------------------------------------------------------------------
def load_lambda():
    path = locate_data("demand_matrix_ems_only_hourly.csv",
                       required_cols=["MODZCTA", "0"])
    df = pd.read_csv(path)
    zips = df["MODZCTA"].tolist()                      # demand node ids, |I| = 44
    if "coordinate" in df.columns:
        coords = df["coordinate"].str.split(expand=True).astype(float)
        lon, lat = coords[0].values, coords[1].values
    else:
        lon = lat = np.full(len(df), np.nan)
    ivl_cols = sorted([c for c in df.columns if c.isdigit()], key=int)
    lam = df[ivl_cols].to_numpy()                      # (44, L) calls/interval
    print(f"[data] {len(ivl_cols)} intervals per day detected")
    return zips, lon, lat, lam


def load_gamma(response_type="ems-only", zips=None, L=None):
    path = locate_data("gamma_by_type_zipcode_hour.csv",
                       required_cols=["response_type", "i", "l", "gamma"])
    g = pd.read_csv(path)
    g = g[g["response_type"] == response_type]
    piv = g.pivot_table(index="i", columns="l", values="gamma")
    piv = piv.reindex(index=zips,
                      columns=range(L) if L else sorted(piv.columns))
    assert not piv.isna().any().any(), \
        "gamma misaligned with demand (zips or interval count)"
    return piv.to_numpy()                              # (44, L)

# ----------------------------------------------------------------------
# 2. Candidate sites J and free-flow travel time delta_ij
# ----------------------------------------------------------------------
def load_csl():
    path = locate_data("Manhattan Ambulance Bases_nJ300.csv",
                       required_cols=["CLUSTER_ID", "XCoord", "YCoord"])
    df = pd.read_csv(path)
    return df["CLUSTER_ID"].tolist(), df["XCoord"].values, df["YCoord"].values


def load_delta_arcgis(zips, site_ids):
    """ArcGIS Network Analyst OD export -> delta_ij (|I| x |J|), free-flow
    minutes. OriginID (1-indexed) == CLUSTER_ID; demand zipcode is embedded
    in Name ('<baseId> - <zipcode>'). NOTE: the gamma file's anchor column j
    is 0-indexed (j = OriginID - 1)."""
    path = locate_data("Manhattan_ambulance_to_demand_theoreticaldistance_nJ300.csv",
                       required_cols=["Name", "OriginID", "Total_TravelTime"])
    df = pd.read_csv(path)
    df["zip"] = df["Name"].str.split(" - ").str[1].astype(int)
    mat = df.pivot_table(index="zip", columns="OriginID",
                         values="Total_TravelTime")
    mat = mat.reindex(index=zips, columns=site_ids)    # align I and J order
    assert not mat.isna().any().any(), "OD matrix has gaps after alignment"
    return mat.to_numpy()

# ----------------------------------------------------------------------
# 3. Relocation-linking constraints -- PLAN A
#    (paper Sec. 6.1.4: eq:planA-y1, eq:planA-y2, eq:planA-budget)
# ----------------------------------------------------------------------
def add_relocation_planA(mdl, x, P, nJ, L, m_p, availability):
    """
    T_p = {l : A_pl = 1} is each facility's own set of available intervals
    (the Definition in Sec. 6.1.4); only CONSECUTIVE elements of T_p are
    ever compared, so an unavailable interval never appears in any
    relocation constraint at all (not frozen -- it simply has no y
    watching it) and can neither consume the budget m_p nor be reported
    as a relocation.

    INDEXING, paper <-> code: the paper writes t_1^p < ... < t_{K_p}^p
    and y_{p,k} for k = 1..K_p-1 (1-based); here T[p] is a 0-based Python
    list, so code y[p, k] corresponds to the paper's y_{p, k+1} and links
    T[p][k] = t_{k+1}^p with T[p][k+1] = t_{k+2}^p.

    availability: (P, L) 0/1 array. Must be concrete -- build_spmp()
    materializes None to all-ones before calling this, under which every
    T_p equals the whole horizon and Plan A reduces exactly to the
    original uniformly-indexed constraints (7)-(9), as stated in the
    paper's closing remark of Sec. 6.1.4.
    m_p: per-facility relocation budget, unchanged.

    Returns:
      y        : ragged gurobipy tupledict, keys (p, k) with
                 k = 0 .. K_p - 2 (NOT the same index space as the old
                 uniform y[p, l]!).
      edge_of  : dict (p, k) -> (l_from, l_to), the REAL interval pair
                 that y[p, k] compares. Needed by anything downstream
                 that used to assume "y[p, l] means the l -> l+1
                 transition".
    """
    T = {p: [l for l in range(L) if availability[p, l] == 1] for p in range(P)}
    for p in range(P):
        K_p = len(T[p])
        if K_p < 1:
            raise ValueError(
                f"facility {p} is not available in any interval (T_p is "
                "empty; the Definition in Sec. 6.1.4 needs K_p >= 1)")
        # m_p <= K_p - 1: the number of chargeable edges in T_p (consecutive
        # available-interval pairs) is exactly K_p - 1, so no feasible
        # trajectory can ever use more than K_p - 1 relocations regardless
        # of the stated budget. This never causes infeasibility or changes
        # the optimal solution -- it only makes eq:planA-budget non-binding
        # for this facility -- so it is a WARNING, not a raised error;
        # m_p is left exactly as given, not silently clipped.
        max_possible = K_p - 1
        if m_p[p] > max_possible:
            print(f"[warn] facility {p}: m_p={m_p[p]} exceeds the structural "
                 f"maximum of {max_possible} relocations (K_p-1, with "
                 f"K_p={K_p} available intervals). eq:planA-budget will be "
                 f"non-binding for this facility; m_p is left as given.")

    y_index = [(p, k) for p in range(P) for k in range(len(T[p]) - 1)]
    y = mdl.addVars(y_index, vtype=GRB.BINARY, name="y_planA")

    edge_of = {}
    for p, k in y_index:
        l_from, l_to = T[p][k], T[p][k + 1]
        edge_of[(p, k)] = (l_from, l_to)  # real interval pair behind code-index k
        for j in range(nJ):
            mdl.addConstr(x[p, j, l_from] - x[p, j, l_to] <= y[p, k])   # eq:planA-y1
            mdl.addConstr(x[p, j, l_to] - x[p, j, l_from] <= y[p, k])   # eq:planA-y2
            # Reverse implication.  With one-hot x at both endpoints, this
            # forces y=0 at a stay; the two rows above force y=1 at a move.
            # Therefore y[p,k] is exactly the physical base change indicator.
            mdl.addConstr(y[p, k] <= 2 - x[p, j, l_from] - x[p, j, l_to])

    for p in range(P):
        ks = [k for (pp, k) in y_index if pp == p]
        if ks:                       # K_p = 1 -> no transitions, no budget row
            mdl.addConstr(gp.quicksum(y[p, k] for k in ks) <= m_p[p])   # eq:planA-budget

    return y, edge_of


def validate_relocation_indicators(x, y, edge_of, P, nJ, m_p=None):
    """Verify that every model y equals the corresponding physical move.

    Returns ``(total_moves, moves_by_ambulance)``.  A mismatch raises an
    error before any CSV can report a false relocation count.
    """
    def selected_site(p, l):
        chosen = [j for j in range(nJ) if x[p, j, l].X > 0.5]
        if len(chosen) != 1:
            raise RuntimeError(
                f"ambulance {p}, interval {l}: expected exactly one selected "
                f"base, found {len(chosen)}")
        return chosen[0]

    moves_by_p = {p: 0 for p in range(P)}
    for (p, k), (l_from, l_to) in edge_of.items():
        moved = int(selected_site(p, l_from) != selected_site(p, l_to))
        y_raw = float(y[p, k].X)
        y_value = int(round(y_raw))
        if abs(y_raw - y_value) > 1e-5 or y_value != moved:
            raise RuntimeError(
                f"relocation mismatch for ambulance {p}, edge "
                f"{l_from}->{l_to}: physical_move={moved}, y={y_raw:.8f}")
        moves_by_p[p] += moved

    if m_p is not None:
        for p in range(P):
            if moves_by_p[p] > m_p[p]:
                raise RuntimeError(
                    f"ambulance {p}: {moves_by_p[p]} physical relocations "
                    f"exceed budget {m_p[p]}")
    return sum(moves_by_p.values()), moves_by_p


def optimize_response_then_min_relocations(
        mdl, x, y, primary_mip_gap=None, response_cap_tolerance=None,
        require_primary_gap=False):
    """Solve response time first and relocation count second, exactly.

    Phase 1 obtains the requested response-time incumbent.  Phase 2 keeps
    response time no worse than that incumbent and proves the minimum integer
    ``sum(y)``.  Phase 3 fixes the selected placement and re-optimizes only
    assignment, so the final reported travel objective is not the phase-2
    relocation objective.  All phase runtimes are included in the total.

    Thus, with a 1% primary gap, the relocation count is the exact minimum
    among deployments whose response objective is no worse than the retained
    1%-gap incumbent.  Set the primary gap to zero if a strict lexicographic
    optimum relative to the globally optimal response objective is required.
    """
    if getattr(mdl, "_lex_solve_complete", False):
        raise RuntimeError("the staged response/relocation solve was already run")
    travel_expr = getattr(mdl, "_travel_expr", None)
    if travel_expr is None:
        raise ValueError("model is missing _travel_expr; build it with build_spmp")

    primary_mip_gap = (float(primary_mip_gap)
                       if primary_mip_gap is not None
                       else float(getattr(mdl, "_primary_mip_gap",
                                          mdl.Params.MIPGap)))
    relocation_expr = getattr(mdl, "_relocation_expr", y.sum())
    original_mip_gap = float(mdl.Params.MIPGap)
    original_abs_gap = float(mdl.Params.MIPGapAbs)
    original_time_limit = float(mdl.Params.TimeLimit)
    original_norel_work = float(mdl.Params.NoRelHeurWork)
    total_runtime = 0.0

    def set_remaining_time(phase):
        if original_time_limit < GRB.INFINITY / 2:
            remaining = original_time_limit - total_runtime
            if remaining <= 1e-6:
                raise RuntimeError(
                    f"no time remains for {phase}; minimum relocation count "
                    "cannot be claimed under the prescribed total time limit")
            mdl.Params.TimeLimit = remaining

    def set_mip_start():
        for var in mdl.getVars():
            var.Start = var.X

    try:
        # Phase 1: primary response-time solve.
        mdl.setObjective(travel_expr, GRB.MINIMIZE)
        mdl.Params.MIPGap = primary_mip_gap
        mdl.Params.MIPGapAbs = original_abs_gap
        print(f"[lex ] phase 1/3: minimize response time "
              f"(target gap={primary_mip_gap:.2%})")
        mdl.optimize()
        total_runtime += float(mdl.Runtime)
        if mdl.SolCount == 0:
            mdl._reported_runtime = total_runtime
            mdl._reported_status = int(mdl.Status)
            return False

        primary_upper = float(travel_expr.getValue())
        primary_bound = float(mdl.ObjBound)
        primary_gap = float(mdl.MIPGap)
        primary_status = int(mdl.Status)
        primary_runtime = float(mdl.Runtime)
        primary_target_met = primary_gap <= primary_mip_gap + 1e-8
        mdl._primary_target_met = primary_target_met
        if require_primary_gap and not primary_target_met:
            raise RuntimeError(
                f"primary response solve stopped at gap={primary_gap:.4%}, "
                f"above the required {primary_mip_gap:.4%}; relocation "
                "minimization was not started")
        cap_tol = (float(response_cap_tolerance)
                   if response_cap_tolerance is not None
                   else max(1e-6, 1e-9 * max(1.0, abs(primary_upper))))
        set_mip_start()

        # Phase 2: exact integer minimization of physical relocations.
        mdl.addConstr(travel_expr <= primary_upper + cap_tol,
                      name="lex_response_cap")
        mdl.setObjective(relocation_expr, GRB.MINIMIZE)
        mdl.Params.MIPGap = 0.0
        mdl.Params.MIPGapAbs = 0.0
        mdl.Params.NoRelHeurWork = 0.0
        set_remaining_time("exact relocation minimization")
        print(f"[lex ] phase 2/3: minimize true relocations exactly while "
              f"response <= {primary_upper + cap_tol:.6f}")
        mdl.optimize()
        total_runtime += float(mdl.Runtime)
        relocation_runtime = float(mdl.Runtime)
        if mdl.SolCount == 0 or mdl.Status != GRB.OPTIMAL:
            raise RuntimeError(
                "relocation phase did not prove optimality; no result will be "
                "reported as the minimum relocation count")

        relocation_optimum = int(round(sum(v.X for v in y.values())))
        if abs(float(mdl.ObjVal) - relocation_optimum) > 1e-5:
            raise RuntimeError("relocation objective is not numerically integral")

        # Phase 3: keep the chosen minimum-relocation placement and recover
        # its nearest-assignment travel objective.  With x fixed this is a
        # very small cleanup solve, not another placement search.
        for var in x.values():
            chosen = int(var.X > 0.5)
            var.LB = chosen
            var.UB = chosen
            var.Start = chosen
        mdl.setObjective(travel_expr, GRB.MINIMIZE)
        mdl.Params.MIPGap = 0.0
        mdl.Params.MIPGapAbs = 0.0
        set_remaining_time("fixed-placement response cleanup")
        print("[lex ] phase 3/3: fix the minimum-relocation placement and "
              "recover its response objective")
        mdl.optimize()
        total_runtime += float(mdl.Runtime)
        cleanup_runtime = float(mdl.Runtime)
        if mdl.SolCount == 0 or mdl.Status != GRB.OPTIMAL:
            raise RuntimeError("fixed-placement response cleanup did not solve")

        final_travel = float(travel_expr.getValue())
        final_relocations = int(round(sum(v.X for v in y.values())))
        if final_relocations != relocation_optimum:
            raise RuntimeError("relocation count changed during response cleanup")
        response_cap = primary_upper + cap_tol
        numerical_tol = max(1e-5, 1e-8 * max(1.0, abs(response_cap)))
        if final_travel > response_cap + numerical_tol:
            raise RuntimeError(
                f"final response {final_travel:.8f} violates its cap "
                f"{response_cap:.8f}")
        if primary_bound > final_travel + numerical_tol:
            raise RuntimeError(
                f"saved primary lower bound {primary_bound:.8f} exceeds the "
                f"final feasible response {final_travel:.8f}")

        # The phase-1 bound remains a valid lower bound for the original
        # response problem; the phase-2/3 restricted-model bounds do not.
        reported_gap = max(0.0, (final_travel - primary_bound) / max(
            abs(final_travel), 1e-10))
        mdl._reported_objective = final_travel
        mdl._reported_best_bound = primary_bound
        mdl._reported_mip_gap = reported_gap
        mdl._reported_runtime = total_runtime
        mdl._reported_status = primary_status
        mdl._primary_runtime = primary_runtime
        mdl._relocation_runtime = relocation_runtime
        mdl._cleanup_runtime = cleanup_runtime
        mdl._minimum_relocations = relocation_optimum
        mdl._relocation_optimal = True
        mdl._primary_target_met = primary_target_met
        mdl._response_cap = response_cap
        mdl._lex_solve_complete = True
        print(f"[lex ] proven minimum relocations={relocation_optimum}; "
              f"final response objective={final_travel:.6f}; "
              f"total solve time={total_runtime:.2f}s")
        return True
    finally:
        mdl.Params.MIPGap = original_mip_gap
        mdl.Params.MIPGapAbs = original_abs_gap
        mdl.Params.TimeLimit = original_time_limit
        mdl.Params.NoRelHeurWork = original_norel_work

# ----------------------------------------------------------------------
# 4. The SPMP model
#    objective (3) s.t. (4)-(12) of the draft, with the linking constraint
#    availability-weighted (eq:avail-link) and (7)-(9) restated over T_p
# ----------------------------------------------------------------------
def build_spmp(lam, gamma, delta_ff, P, m_p, I_p=None, L=None,
               relax_z=True, availability=None, mip_gap=0.01,
               reloc_eps=0.0, run_id=None, log_dir=None):
    """
    lam, gamma  : (nI, L) arrays
    delta_ff    : (nI, nJ) free-flow minutes
    P           : number of facilities
    m_p         : list of relocation budgets, len P
    I_p         : dict p -> iterable of j-indices (dispatch zone). None = all J.
    availability: optional (P, L) 0/1 matrix A_pl (paper Sec. 6.1.4).
                  A_pl = 1 iff ambulance p is AVAILABLE during interval l;
                  A_pl = 0 iff UNAVAILABLE (busy >= 50% of the interval
                  under the paper's threshold rule). Three consequences,
                  matching the paper text one-to-one:
                  (i)  base persistence -- the one-base-per-interval
                       constraint (4) holds for ALL l, so an unavailable
                       facility keeps its base;
                  (ii) closed to demand -- A enters eq:avail-link,
                       z_ijl <= sum_p A_pl x_pjl, so that retained base
                       serves nothing while A_pl = 0 unless another
                       available unit is co-located there;
                  (iii) relocation accounting -- a movement is charged
                       only between two consecutive AVAILABLE intervals
                       (eq:planA-y1/y2/budget), never entering or inside
                       an unavailable stretch.
                  None = always available, under which Plan A reduces
                  exactly to the original uniform l -> l+1 formulation.
                  A wider matrix (P, >= L) is accepted and sliced to
                  (P, L); a matrix leaving any interval with zero
                  available facilities is rejected as infeasible.
    relax_z     : declare z continuous on [0,1]; valid for the uncapacitated
                  assignment (integrality proposition), branching on (x, y) only.
    reloc_eps   : retained only for backward-compatible function calls. It
                  is no longer put in the scalar objective; exact relocation
                  minimization is performed by
                  optimize_response_then_min_relocations().
    run_id, log_dir : if run_id is given, the model's Gurobi log is pointed
                  at log_dir/run_{run_id}_milp.log (log_dir defaults to
                  LOGDIR) before any constraints are added; see
                  start_gurobi_log(). None = no log file (unchanged
                  behavior, e.g. for sweep_fleet_size's many small solves).
    Returns: mdl, x, y, z, edge_of
      edge_of[(p, k)] -> (l_from, l_to): the real interval pair y[p, k]
      compares (see add_relocation_planA).
    """
    nI, Lfull = lam.shape
    nJ = delta_ff.shape[1]
    L = L or Lfull

    # Availability matrix A_pl (paper Sec. 6.1.4). Validated here so an
    # inconsistent empirical matrix fails fast with a readable message
    # instead of a bare Gurobi INFEASIBLE later.
    if availability is None:
        availability = np.ones((P, L), dtype=int)
    else:
        availability = np.asarray(availability)
        if availability.shape[0] != P or availability.shape[1] < L:
            raise ValueError(
                f"availability must have shape ({P}, >= {L}); got "
                f"{availability.shape}")
        availability = availability[:, :L]
        uncovered = [l for l in range(L) if int(availability[:, l].sum()) == 0]
        if uncovered:
            raise ValueError(
                "infeasible availability matrix: no facility is available "
                f"in interval(s) {uncovered}. eq:avail-link then forces "
                "z = 0 at every node there, contradicting the assignment "
                "constraint (5); every interval needs at least one "
                "available facility.")

    # objective coefficient w = lambda_il * gamma_il * delta_ij
    w = lam[:, :L, None] * gamma[:, :L, None] * delta_ff[:, None, :]  # (I, L, J)

    mdl = gp.Model("SPMP")
    configure_reproducible_params(mdl, mip_gap=mip_gap)
    mdl.Params.NoRelHeurWork = 180
    mdl._reloc_eps = 0.0
    if run_id is not None:
        start_gurobi_log(mdl, run_id, method="milp", log_dir=log_dir)

    x = mdl.addVars(P, nJ, L, vtype=GRB.BINARY, name="x")
    ztype = GRB.CONTINUOUS if relax_z else GRB.BINARY
    z = mdl.addVars(nI, nJ, L, vtype=ztype, lb=0.0, ub=1.0, name="z")

    # (4) base persistence: each facility maintains exactly one base in its
    # zone in EVERY interval, available or not -- an unavailable facility
    # keeps its base; it is merely closed to demand via eq:avail-link
    for p in range(P):
        zone = list(I_p[p]) if I_p else range(nJ)
        for l in range(L):
            mdl.addConstr(gp.quicksum(x[p, j, l] for j in zone) == 1)

    # (10) forbid placement outside the dispatch zone
    if I_p:
        for p in range(P):
            zone = set(I_p[p])
            for j in range(nJ):
                if j not in zone:
                    for l in range(L):
                        x[p, j, l].ub = 0.0

    # (5) every demand node served exactly once per interval
    for i in range(nI):
        for l in range(L):
            mdl.addConstr(gp.quicksum(z[i, j, l] for j in range(nJ)) == 1)

    # eq:avail-link: z_ijl <= sum_p A_pl x_pjl -- demand can be served from
    # node j during interval l only if a facility co-located there is
    # AVAILABLE in that interval
    occ = {(j, l): gp.quicksum(int(availability[p, l]) * x[p, j, l]
                              for p in range(P))
           for j in range(nJ) for l in range(L)}
    for i in range(nI):
        for j in range(nJ):
            for l in range(L):
                mdl.addConstr(z[i, j, l] <= occ[j, l])

    # Exact Plan-A relocation linkage and budget, restated over T_p.
    y, edge_of = add_relocation_planA(mdl, x, P, nJ, L, m_p, availability)

    travel_expr = gp.quicksum(
        w[i, l, j] * z[i, j, l]
        for i in range(nI) for j in range(nJ) for l in range(L))
    mdl._travel_expr = travel_expr
    mdl._relocation_expr = y.sum()
    mdl._primary_mip_gap = float(mip_gap)
    mdl._edge_of = edge_of
    mdl.setObjective(travel_expr, GRB.MINIMIZE)

    return mdl, x, y, z, edge_of

# ----------------------------------------------------------------------
# 5. Solve and export the plan for the simulation layer
# ----------------------------------------------------------------------
def extract_solution(mdl, x, y, P, nJ, L, site_ids, availability=None):
    """Computes the headline solve metrics (objective, best bound, mip gap,
    runtime, relocations) as a plain dict. The (re)location plan itself is
    NOT written here -- it is already available as CSV via
    ambulance_trajectory.csv / ambulance_base_trajectory.csv
    (export_reports()); this function only feeds log_run()."""
    def base(p, l):
        for j in range(nJ):
            if x[p, j, l].X > 0.5:
                return int(site_ids[j])
        return None
    def locate(p, l):                 # service view: null while unavailable
        if availability is not None and not availability[p, l]:
            return None
        return base(p, l)

    edge_of = getattr(mdl, "_edge_of", None)
    if edge_of is None:
        raise ValueError("model is missing _edge_of; cannot verify relocations")
    y_sum, reloc_by_p = validate_relocation_indicators(
        x, y, edge_of, P, nJ)
    travel_value = getattr(mdl, "_reported_objective",
                           float(mdl._travel_expr.getValue()))
    best_bound = getattr(mdl, "_reported_best_bound", mdl.ObjBound)
    mip_gap = getattr(mdl, "_reported_mip_gap", mdl.MIPGap)
    runtime = getattr(mdl, "_reported_runtime", mdl.Runtime)
    sol = {
        "objective_travel_time": travel_value,
        # Kept for compatibility with existing CSV schemas; there is no
        # epsilon penalty in the objective anymore.
        "objective_with_penalty": travel_value,
        "best_bound": best_bound,
        "mip_gap": mip_gap,
        "runtime_s": runtime,
        "total_relocations": y_sum,
        "relocation_optimal": bool(getattr(mdl, "_relocation_optimal", False)),
        "primary_runtime_s": getattr(mdl, "_primary_runtime", runtime),
        "relocation_runtime_s": getattr(mdl, "_relocation_runtime", 0.0),
        "cleanup_runtime_s": getattr(mdl, "_cleanup_runtime", 0.0),
        "trajectory": {str(p): [locate(p, l) for l in range(L)]
                       for p in range(P)},  # CLUSTER_ID per interval, null = unavailable
        "relocations": {str(p): reloc_by_p[p] for p in range(P)},
    }
    return sol


def log_run(sol, summary, P, L, m_p, out=os.path.join(OUTDIR, "run_log.csv")):
    """Appends one row per run to run_log.csv so replications / parameter
    sweeps can be compared side by side: objective z, best bound, mip gap,
    runtime, and the demand-weighted average response time."""
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "P": P,
        "L": L,
        "relocation_budget_total": sum(m_p),
        "objective_travel_time": round(sol["objective_travel_time"], 3),
        "objective_with_penalty": round(sol["objective_with_penalty"], 3),
        "best_bound": round(sol["best_bound"], 3),
        "mip_gap": round(sol["mip_gap"], 5),
        "runtime_s": round(sol["runtime_s"], 2),
        "total_relocations_used": sol["total_relocations"],
        "total_weighted_travel_time": summary["total_weighted_travel_time"],
        "expected_total_calls": summary["expected_total_calls"],
        "avg_response_time_min": summary["avg_response_time_min"],
    }
    df = pd.DataFrame([row])
    df.to_csv(out, mode="a", header=not os.path.isfile(out), index=False)
    print(f"[out ] run logged -> {out}")

# ----------------------------------------------------------------------
# 6. Availability matrix A_pl -- EXOGENOUS, loaded from CSV
#    (the synthetic generator formerly here is removed: A is empirical
#     data per Sec. 6.1.4, not something this pipeline may fabricate)
# ----------------------------------------------------------------------
def load_availability(path, P=None, L=None):
    """Read the exogenous availability matrix A_pl from CSV.

    Expected layout: one row per ambulance, one column per interval,
    with an index column of ambulance labels and interval numbers as the
    header (the same layout previously written by the generator, so an
    existing availability_A.csv stays readable).

    P: if given and SMALLER than the number of rows, the FIRST P rows are
       used (the row-slicing convention agreed for the DOE: the P=3/P=10
       cells reuse the leading rows of the full-fleet matrix). If P is
       LARGER than the number of rows, that is an error -- rows cannot be
       invented.
    L: if given, the matrix must have at least L columns (extra columns
       are sliced off by build_spmp itself).
    """
    df = pd.read_csv(path, index_col=0)
    A = df.to_numpy()
    if not np.isin(A, [0, 1]).all():
        raise ValueError(f"{path}: availability must be strictly 0/1; "
                         f"found {sorted(np.unique(A))[:5]}")
    A = A.astype(int)
    if P is not None:
        if A.shape[0] < P:
            raise ValueError(f"{path}: matrix has {A.shape[0]} ambulances "
                             f"but P={P} requested -- cannot invent rows")
        if A.shape[0] > P:
            print(f"[data] availability: using first {P} of {A.shape[0]} rows "
                 f"(row-slicing convention for P sweeps)")
            A = A[:P, :]
    if L is not None and A.shape[1] < L:
        raise ValueError(f"{path}: matrix has {A.shape[1]} intervals, "
                         f"need at least L={L}")
    uncovered = [l for l in range(A.shape[1]) if A[:, l].sum() == 0]
    if uncovered:
        raise ValueError(f"{path}: no facility available in interval(s) "
                         f"{uncovered} -- model would be infeasible")
    print(f"[data] availability -> {path}  shape={A.shape}  "
         f"available/interval min={A.sum(0).min()} max={A.sum(0).max()}")
    return A


# ----------------------------------------------------------------------
# 7. Post-solve reports: three CSVs for the case study
# ----------------------------------------------------------------------
def export_reports(x, y, z, P, nI, nJ, L, site_ids, zips,
                   delta_ff, gamma, edge_of, lam=None, A=None, m_p=None,
                   outdir=None):
    """Writes:
    1. ambulance_trajectory.csv : one row per ambulance, one column per
       interval, cell = CLUSTER_ID of its standby node ('' = unavailable).
       Unchanged by Plan A -- built straight from x, not y.
    2. demand_assignments.csv   : one row per (interval, demand node).
       Unchanged by Plan A -- built from x, z, not y.
    3. relocation_ledger.csv    : one row per pair of CONSECUTIVE available
       intervals of each ambulance (via edge_of), NOT one row per raw
       interval. The column unavailable_intervals_skipped = l_to - l_from - 1
       shows how many unavailable intervals the edge spans (0 when the two
       available intervals are adjacent) -- mirroring the paper sentence
       "regardless of how many unavailable intervals lie between t_k^p and
       t_{k+1}^p". A raw l -> l+1 step lying entirely inside an unavailable
       stretch has no y watching it, so it has no row here; the per-interval
       base is still visible in ambulance_base_trajectory.csv.
       "event"/cumulative counts are derived from the ACTUAL trajectory.
       y_model_value must be identical; a mismatch raises an error rather
       than writing a misleading report.
    4. avg_travel_time_by_interval.csv (only when lam is given): one row
       per interval l, the demand-weighted average travel time
       sum_i lambda_il*travel_time_il / sum_i lambda_il (same weighting as
       avg_response_time_min, but broken out per period instead of pooled
       over the whole day).

    Returns the summary dict (total_weighted_travel_time,
    expected_total_calls, avg_response_time_min) when lam is given, for
    log_run() to fold into run_log.csv; else None.
    """
    outdir = outdir or OUTDIR

    # --- trajectories: base view (always defined) + service view ---------
    def base(p, l):
        for j in range(nJ):
            if x[p, j, l].X > 0.5:
                return j
        return None
    traj = {p: [base(p, l) for l in range(L)] for p in range(P)}
    is_avail = (lambda p, l: True) if A is None else (lambda p, l: bool(A[p, l]))
    verified_total, verified_by_p = validate_relocation_indicators(
        x, y, edge_of, P, nJ, m_p=m_p)

    # service view (blank while unavailable) -- consumed by the simulation layer
    tdf = pd.DataFrame(
        {l: [(int(site_ids[traj[p][l]]) if is_avail(p, l) else "")
             for p in range(P)] for l in range(L)},
        index=[f"amb_{p}" for p in range(P)])
    tdf.index.name = "ambulance"
    tdf.to_csv(os.path.join(outdir, "ambulance_trajectory.csv"))
    # base view (every interval, available or not -- base persistence)
    bdf = pd.DataFrame(
        {l: [int(site_ids[traj[p][l]]) for p in range(P)] for l in range(L)},
        index=[f"amb_{p}" for p in range(P)])
    bdf.index.name = "ambulance"
    bdf.to_csv(os.path.join(outdir, "ambulance_base_trajectory.csv"))

    # --- demand assignments ---------------------------------------------
    rows = []
    reassigned = 0
    for l in range(L):
        at_node = {}
        for p in range(P):
            if is_avail(p, l):                 # only available units serve
                at_node.setdefault(traj[p][l], []).append(f"amb_{p}")
        active = list(at_node.keys())
        for i in range(nI):
            j_mdl = max(range(nJ), key=lambda jj: z[i, jj, l].X)  # incumbent
            j = min(active, key=lambda jj: delta_ff[i, jj])       # nearest
            reassigned += (j != j_mdl)
            rows.append({
                "hour": l,
                "demand_MODZCTA": zips[i],
                "assigned_node_CLUSTER_ID": int(site_ids[j]),
                "ambulances_at_node": ";".join(at_node[j]),
                "freeflow_min": round(delta_ff[i, j], 3),
                "congestion_gamma": round(gamma[i, l], 3),
                "travel_time_min": round(gamma[i, l] * delta_ff[i, j], 3),
            })
    adf = pd.DataFrame(rows)
    adf.to_csv(os.path.join(outdir, "demand_assignments.csv"), index=False)
    if reassigned:
        print(f"[post] reassigned {reassigned} allocations to the nearest active node")

    # --- summary: total vs average response time --------------------------
    summary = None
    if lam is not None:
        lam_col = np.array([lam[i, l] for l in range(L) for i in range(nI)])
        tt_col = adf["travel_time_min"].to_numpy()
        total_wtt = float((lam_col * tt_col).sum())
        total_calls = float(lam_col.sum())
        summary = {
            "total_weighted_travel_time": round(total_wtt, 2),
            "expected_total_calls": round(total_calls, 2),
            "avg_response_time_min": round(total_wtt / total_calls, 3),
        }

        # --- average travel time PER INTERVAL (period), demand-weighted:
        # avg_l = sum_i lambda_il * travel_time_il / sum_i lambda_il
        per_l = pd.DataFrame({"hour": adf["hour"].to_numpy(),
                              "lambda_il": lam_col,
                              "weighted_travel_time": lam_col * tt_col})
        per_l = per_l.groupby("hour", as_index=False).agg(
            expected_calls=("lambda_il", "sum"),
            total_weighted_travel_time=("weighted_travel_time", "sum"))
        per_l["avg_travel_time_min"] = (per_l["total_weighted_travel_time"] /
                                        per_l["expected_calls"])
        per_l = per_l.round(3)
        per_l.to_csv(os.path.join(outdir, "avg_travel_time_by_interval.csv"),
                     index=False)
        print(f"[out ] summary -> {summary}")
        print(f"[out ] avg travel time by interval -> "
             f"{os.path.join(outdir, 'avg_travel_time_by_interval.csv')}")

    # --- relocation ledger: one row per Plan-A edge (T_p), not per raw hour
    rows = []
    for p in range(P):
        edges_p = sorted((k, edge_of[(pp, k)]) for (pp, k) in edge_of if pp == p)
        used = 0
        budget = m_p[p] if m_p is not None else None
        for k, (l_from, l_to) in edges_p:
            a, b = traj[p][l_from], traj[p][l_to]
            moved = int(a != b)
            y_value = int(round(y[p, k].X))
            if y_value != moved:
                raise RuntimeError(
                    f"relocation mismatch for ambulance {p}, "
                    f"{l_from}->{l_to}: move={moved}, y={y_value}")
            event = "relocate" if moved else "stay"
            used += moved
            rows.append({
                "ambulance": f"amb_{p}",
                "transition": f"{l_from}->{l_to}",
                "unavailable_intervals_skipped": l_to - l_from - 1,
                "from_node": int(site_ids[a]),
                "to_node": int(site_ids[b]),
                "event": event,
                "y_model_value": y_value,
                "relocations_used_cum": used,
                "relocations_remaining": ("" if budget is None else budget - used),
            })
        if used != verified_by_p[p]:
            raise RuntimeError(
                f"ambulance {p}: ledger count {used} != verified count "
                f"{verified_by_p[p]}")
    if sum(verified_by_p.values()) != verified_total:
        raise RuntimeError("internal relocation total mismatch")
    pd.DataFrame(rows).to_csv(
        os.path.join(outdir, "relocation_ledger.csv"), index=False)

    print(f"[out ] 3 reports -> {outdir}")
    return summary


# ----------------------------------------------------------------------
# 8. Experiment: average response time vs fleet size P
# ----------------------------------------------------------------------
def sweep_fleet_size(P_list, lam, gamma, delta_ff, zips, site_ids, L=24,
                     m_per_amb=10, availability_csv=None,
                     mip_gap=0.01, out=None):
    """Solves the SPMP for each P in P_list and records the demand-weighted
    AVERAGE response time  = objective / total expected calls.
    availability_csv: path to the exogenous A matrix; each P level uses the
    FIRST P rows (row-slicing convention). None = always-available fleet.
    Writes fleet_size_sweep.csv: P, avg_response_min, total_wtt, best_bound,
    runtime, gap."""
    out = out or os.path.join(OUTDIR, "fleet_size_sweep.csv")
    total_calls = float(lam[:, :L].sum())
    rows = []
    for P in P_list:
        A = (load_availability(availability_csv, P=P, L=L)
             if availability_csv else None)
        mdl, x, y, z, edge_of = build_spmp(lam, gamma, delta_ff, P, [m_per_amb] * P,
                                           L=L, availability=A, mip_gap=mip_gap)
        mdl.Params.OutputFlag = 0
        optimize_response_then_min_relocations(
            mdl, x, y, primary_mip_gap=mip_gap)
        wtt = mdl._reported_objective
        rows.append({"P": P,
                     "avg_response_min": round(wtt / total_calls, 3),
                     "total_weighted_travel_time": round(wtt, 2),
                     "best_bound": round(mdl._reported_best_bound, 2),
                     "runtime_s": round(mdl._reported_runtime, 1),
                     "mip_gap": round(mdl._reported_mip_gap, 4)})
        print(f"[sweep] P={P}: avg response = {rows[-1]['avg_response_min']} min "
              f"({rows[-1]['runtime_s']}s)")
        mdl.dispose()
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[out ] sweep -> {out}")
    return pd.DataFrame(rows)

if __name__ == "__main__":
    print("Running:", os.path.abspath(__file__))

    AVAILABILITY_CSV = os.path.join(SCRIPT_DIR, "availability_A.csv")  # <- your exogenous A matrix

    zips, dlon, dlat, lam = load_lambda()
    L = lam.shape[1]                                   # 24 hourly / 48 half-hour
    gamma = load_gamma(zips=zips, L=L)
    site_ids, slon, slat = load_csl()
    delta_ff = load_delta_arcgis(zips, site_ids)
    print(f"lambda {lam.shape}, gamma {gamma.shape}, delta {delta_ff.shape}")

    P = 15
    m_p = [6] * P                                     # relocation budgets
    A = load_availability(AVAILABILITY_CSV, P=P, L=L)
    print("available per interval:", A.sum(axis=0))

    RUN_ID = datetime.now().strftime("%Y%m%d-%H%M%S")
    mdl, x, y, z, edge_of = build_spmp(lam, gamma, delta_ff, P, m_p, L=L,
                                       availability=A, run_id=RUN_ID)

    RUN_TUNE = False        # set True once to let Gurobi search parameters
    if RUN_TUNE:
        mdl.Params.TuneTimeLimit = 1800
        mdl.tune()
        if mdl.tuneResultCount > 0:
            mdl.getTuneResult(0)
            mdl.write(os.path.join(OUTDIR, "tuned.prm"))

    optimize_response_then_min_relocations(mdl, x, y)

    runtime = mdl._reported_runtime
    status = mdl._reported_status
    record_run(mdl, RUN_ID, method="milp")

    if mdl.SolCount > 0:
        gap = mdl._reported_mip_gap
        sol = extract_solution(mdl, x, y, P, len(site_ids), L, site_ids,
                               availability=A)
        summary = export_reports(x, y, z, P, len(zips), len(site_ids), L, site_ids, zips,
                                 delta_ff, gamma, edge_of, lam=lam, A=A, m_p=m_p)
        log_run(sol, summary, P, L, m_p)
        print("objective:", sol["objective_travel_time"])
        print("best bound:", sol["best_bound"])
        print("relocations used:", sol["relocations"])
    else:
        gap = None
        print(f"[warn] no feasible solution found (status="
              f"{_STATUS_NAMES.get(mdl.Status, mdl.Status)}); "
              f"see logs/run_{RUN_ID}_milp.log -- skipping solution export")

 
