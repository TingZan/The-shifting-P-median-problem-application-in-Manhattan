# -*- coding: utf-8 -*-
"""
ESTDH_T -- safeguarded look-ahead rolling horizon for the SPMP
==============================================================
The temporal decomposition of paper Sec. 5.2 / Algorithm 1 on its own --
NO spatial partition into districts and no equity fleet allocation. The
whole service region (all demand nodes, all candidate sites, all P
ambulances) is solved window by window: iteration h optimizes the window
W_h of o + v intervals but commits only its first o intervals D_h; the
look-ahead part W_h \\ D_h stays provisional and is re-optimized by the
next window.

Each window model is the monolithic SPMP of the monolithic MILP helpers
(one base per ambulance and interval, availability-weighted linking
z_ijl <= sum_p A_pl x_pjl, exact Plan-A relocation linkage over each
ambulance's consecutive AVAILABLE intervals) restricted to W_h, plus the
rolling-horizon rows of the paper with the district index dropped:

  * carry-forward (Alg. 1, line 10): the most recent committed location of
    each ambulance is the predecessor state of W_h, so a relocation from
    the last committed interval into W_h is charged in W_h;
  * remaining budget, eq. (9): the relocations entering W_h are at most
    R_p^h, with R_p^1 = m_p and, eq. (10), R_p^{h+1} = R_p^h minus the
    relocations whose destination interval was committed in D_h;
  * safeguards, eq. (11): for every earlier window W_q that still holds
    uncommitted intervals, its committed cost before tau_h plus its
    re-optimized cost from tau_h on is at most (1 + eps) * B_q, where B_q
    is the objective of window q's incumbent when it was first solved.

Pipeline (run_estdh):
  1. data                        lambda_il, gamma_il (milp.load_lambda /
                                  load_gamma), candidate sites + delta_ij
                                  (load_sites / load_delta), exogenous
                                  availability A_pl (milp.load_availability)
  2. make_rolling_windows()      H = ceil(L/o) windows       (lines 3, 7-9)
  3. solve_rolling_horizon()     per window build_window_spmp(), solve it
                                  lexicographically -- response time, then
                                  the minimum number of relocations, exact
                                  up to a per-window time limit
                                  (_solve_window_lexicographic) -- record
                                  B_h, commit D_h, update R_p^{h+1}
                                                                (lines 5-18)
  4. export_reports()            CSV reports of the committed plan
  5. evaluate_global_dispatch()  fix the committed plan x-hat and dispatch
                                  every demand node to its nearest AVAILABLE
                                  ambulance: the reported objective Z
                                                               (lines 20-21)
  6. log_rolling_horizon_run() /
     record_estdh_total()        one row in estdh_t_run_log.csv and one
                                  "estdh_total" row in logs/summary_results.csv

Temporal parameters (run_estdh keywords; paper notation in brackets):
  commit_intervals    [o >= 1]    intervals committed per iteration
  lookahead_intervals [v >= 0]    provisional look-ahead intervals
  safeguard_eps       [eps >= 0]  tolerance of the safeguards (11)
  relocation_time_limit           stop rule: per-window cap, in seconds
                                  (default 3600), on the exact relocation
                                  minimization; None = proven minimum in
                                  every window
  commit_intervals >= L (with relocation_time_limit=None) gives ONE
  full-horizon window, i.e. exactly the monolithic MILP (milp.build_spmp);
  v = 0 is the plain rolling horizon without look-ahead, under which no
  safeguard is ever active.

INDEXING, paper <-> code: the paper numbers iterations h = 1..H and
intervals 1..L; here both are 0-based, so code window h is the paper's
iteration h+1, tau_h = h*o, and W_h / D_h hold 0-based interval indices
(the same "0".."L-1" interval columns every CSV report uses).

Data inputs:
  demand_matrix_ems_only_hourly.csv, gamma_by_type_zipcode_hour.csv,
  availability_A.csv / availability_A_plus60.csv
                                         (via the monolithic MILP helpers)
  candidate sites + OD matrix -- the bases_csv/distance_csv params to
  run_estdh(): both None = the full 300-site pool (milp.load_csl() /
  milp.load_delta_arcgis()); otherwise a MATCHING DOE pair
  "Manhattan Ambulance Bases_nJ{nJ}.csv" +
  "Manhattan_ambulance_to_demand_theoreticaldistance_nJ{nJ}.csv"
  (see doe_cell_to_files.csv for the (P, q_p) <-> nJ pairing).

  The monolithic MILP helpers come from test.py if it exists next to this
  script, else from 'monolithic milp .py' -- see _load_milp_helpers().

Output (written to the configured experiment folder):
  estdh_ambulance_trajectory.csv       committed plan, service view
                                        (blank = unavailable)
  estdh_ambulance_base_trajectory.csv  committed plan, base view
  estdh_demand_assignments.csv         nearest-available dispatch of the
                                        committed plan, per (interval, node)
  estdh_relocation_ledger.csv          one row per Plan-A edge; the
                                        committed_window column is the window
                                        h whose D_h committed the transition
  estdh_window_log.csv                 one row per window: W_h, D_h, active
                                        safeguards, B_h, R_p^h before/after
  estdh_t_run_log.csv                  one appended row per run
  logs/run_{run_id}_estdh_zone_NA_window_{h}.{log,lp,sol,prm}
                                        per-window solver artifacts
  logs/summary_results.csv             per-window rows + one "estdh_total" row
"""

import csv
import importlib.util
import math
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_milp_helpers():
    """Load the monolithic-MILP helper module this file calls `milp`.

    It used to be test.py, which has since been renamed to
    'monolithic milp .py' -- a filename no import statement can name.
    Without a local test.py, a bare `import test` silently returns Python's
    own stdlib `test` package instead, and the first milp.load_*() call
    fails. Load a local test.py if one exists (the original layout),
    otherwise the renamed file, by path."""
    for filename in ("test.py", "monolithic milp .py"):
        path = os.path.join(SCRIPT_DIR, filename)
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("spmp_milp", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise ImportError(
        "monolithic MILP helpers not found: expected test.py or "
        f"'monolithic milp .py' in {SCRIPT_DIR}")


milp = _load_milp_helpers()

# A new folder for the rolling-horizon runs, so earlier ESTDH results
# already stored in the "N full availability ESTDH ..." folders are not
# overwritten. Rename it together with the settings in __main__.
OUTPUT_FOLDER = "29 ESTDH_T m(p)=25 p=90 qp=300 o=4 v=4 penalty=0.1"
OUTDIR = os.path.join(SCRIPT_DIR, OUTPUT_FOLDER)
os.makedirs(OUTDIR, exist_ok=True)

# Options for large instances (the 500 m grid case study); both off by
# default, which is the setting of all earlier runs.
#   PRIMARY_TIME_LIMIT  seconds for a window's phase-1 solve (and for the
#                       warm start below); a window stopped by it keeps its
#                       best plan and reports its gap instead of failing.
#   FIRST_WINDOW_TIME_LIMIT  phase-1 limit of window 0, whose root LP (no
#                       committed start positions) is far slower than the
#                       others'; None = PRIMARY_TIME_LIMIT.
#   NO_MOVE_WARM_START  window 0 (which has no MIP start) first solves the
#                       same window with no relocations, y = 0, and uses that
#                       plan as the MIP start -- feasible for any m_p >= 0.
#   WINDOW_NOREL_WORK   Gurobi NoRelHeurWork of every window (None = the
#                       share 180*|D_h|/L below).  On the grid the root LP of
#                       a window takes ~20 min, and the no-relaxation
#                       heuristic finds plans within 0.5% of its bound first.
PRIMARY_TIME_LIMIT = None
FIRST_WINDOW_TIME_LIMIT = None
WINDOW_NOREL_WORK = None
NO_MOVE_WARM_START = False

# The monolithic helpers own the Gurobi log/solution writer used by the
# window models. Redirect it as well so every artifact from this run is
# kept under the same experiment folder; its SCRIPT_DIR remains unchanged
# for inputs.
milp.LOGDIR = os.path.join(OUTDIR, "logs")


# ----------------------------------------------------------------------
# 1. Candidate sites and free-flow travel time delta_ij
# ----------------------------------------------------------------------
def load_sites(bases_csv=None):
    """Candidate site ids and coordinates.

    bases_csv=None (default): the full 300-site pool via milp.load_csl().
    bases_csv="Manhattan Ambulance Bases_nJ{nJ}.csv": one of the 7 DOE
      candidate-site subsets -- pass the MATCHING distance_csv to
      load_delta() (see doe_cell_to_files.csv).

    Returns (site_ids, slon, slat)."""
    if bases_csv is None:
        site_ids, slon, slat = milp.load_csl()
    else:
        path = milp.locate_data(bases_csv,
                                required_cols=["CLUSTER_ID", "XCoord", "YCoord"])
        df = pd.read_csv(path, encoding="utf-8-sig")
        site_ids = df["CLUSTER_ID"].tolist()
        slon, slat = df["XCoord"].values, df["YCoord"].values
    print(f"[data] {len(site_ids)} candidate sites (from "
          f"{os.path.basename(bases_csv) if bases_csv else 'full 300-site pool'})")
    return site_ids, slon, slat


def load_delta(zips, site_ids, distance_csv=None):
    """delta_ij (|I| x |J|) free-flow minutes. distance_csv=None ->
    milp.load_delta_arcgis() (the full 300-site OD file). Otherwise reads
    the given file directly -- MUST be the theoretical-distance file that
    matches whichever bases_csv was passed to load_sites (same nJ, per
    doe_cell_to_files.csv), or the OD matrix won't align with
    site_ids and every row will fail the completeness assert below."""
    if distance_csv is None:
        return milp.load_delta_arcgis(zips, site_ids)
    path = milp.locate_data(distance_csv,
                            required_cols=["Name", "OriginID", "Total_TravelTime"])
    df = pd.read_csv(path)
    df["zip"] = df["Name"].str.split(" - ").str[1].astype(int)
    mat = df.pivot_table(index="zip", columns="OriginID", values="Total_TravelTime")
    mat = mat.reindex(index=zips, columns=site_ids)
    assert not mat.isna().any().any(), (
        f"{distance_csv}: OD matrix has gaps after aligning to site_ids -- "
        "does this distance file match the bases_csv passed to "
        "load_sites (same nJ)?")
    return mat.to_numpy()


# ----------------------------------------------------------------------
# 2. Rolling windows and Plan-A relocation edges
# ----------------------------------------------------------------------
def make_rolling_windows(L, commit_intervals, lookahead_intervals):
    """Rolling windows of Algorithm 1, lines 3 and 7-9:

        H = ceil(L / o),   tau_h = h * o,
        W_h = {tau_h, ..., min(tau_h + o + v, L) - 1}    optimized
        D_h = {tau_h, ..., min(tau_h + o,     L) - 1}    committed

    0-based (code window h is the paper's iteration h+1). Hence D_h is a
    subset of W_h, the D_h partition 0..L-1, and every look-ahead interval
    of W_h \\ D_h also lies in W_{h+1}, so a provisional interval is always
    re-optimized before it is committed. o >= L gives the single
    full-horizon window W_0 = D_0 = {0, ..., L-1} (the monolithic MILP).
    Returns a list of dicts with keys h, tau, W, D."""
    o, v = commit_intervals, lookahead_intervals
    if o < 1 or int(o) != o:
        raise ValueError(f"commit_intervals (o) must be an integer >= 1, got {o!r}")
    if v < 0 or int(v) != v:
        raise ValueError(f"lookahead_intervals (v) must be an integer >= 0, got {v!r}")
    o, v = int(o), int(v)
    windows = []
    for h in range(math.ceil(L / o)):
        tau = h * o
        windows.append({"h": h, "tau": tau,
                        "W": list(range(tau, min(tau + o + v, L))),
                        "D": list(range(tau, min(tau + o, L)))})
    return windows


def plan_a_edges(A, m_p):
    """Full-horizon Plan-A edges of every ambulance p: the pairs of
    CONSECUTIVE available intervals (t_k, t_{k+1}) of T_p = {l : A_pl = 1},
    i.e. exactly the edges milp.add_relocation_planA() links, so an
    unavailable stretch never consumes budget. A window models edge k of p
    iff its destination t_{k+1} lies in W_h (the paper's "l+1 in W_h" of
    eq. 9, restated over T_p); y[p, k] therefore means the same edge in
    every window. Returns {p: [(l_from, l_to), ...]}."""
    edges = {}
    for p in range(A.shape[0]):
        T_p = [l for l in range(A.shape[1]) if A[p, l] == 1]
        K_p = len(T_p)
        if K_p < 1:
            raise ValueError(
                f"facility {p} is not available in any interval (T_p is "
                "empty; the Definition in Sec. 6.1.4 needs K_p >= 1)")
        # Same warning as milp.add_relocation_planA(): never infeasible,
        # the budget is merely non-binding; m_p is left exactly as given.
        if m_p[p] > K_p - 1:
            print(f"[warn] facility {p}: m_p={m_p[p]} exceeds the structural "
                  f"maximum of {K_p - 1} relocations (K_p-1, with "
                  f"K_p={K_p} available intervals). eq:planA-budget will be "
                  f"non-binding for this facility; m_p is left as given.")
        edges[p] = list(zip(T_p[:-1], T_p[1:]))
    return edges


# ----------------------------------------------------------------------
# 3. The SPMP restricted to one window
# ----------------------------------------------------------------------
def build_window_spmp(lam, gamma, delta_ff, A, window, edges, carry_in,
                      remaining_budget, safeguards, committed_cost,
                      safeguard_eps, mip_gap, start_site=None,
                      norel_work=180):
    """Build the SPMP restricted to the window W_h -- Algorithm 1, lines
    11-12 -- over the whole system (every demand node, site and ambulance).

    Over the intervals of W_h this is the model of milp.build_spmp(): one
    base per ambulance and interval, every demand node served once, the
    availability-weighted linking z_ijl <= sum_p A_pl x_pjl and the exact
    Plan-A relocation linkage. The rolling horizon adds:

      * carry-forward (line 10): a Plan-A edge (l_from, l_to) with l_to in
        W_h but l_from < tau_h starts from the COMMITTED site
        c = carry_in[p, l_from]; its indicator is then the exact move flag
        y = 1 - x[p, c, l_to], so a relocation from the last committed
        interval into W_h is charged in this window;
      * remaining budget (eq. 9): the sum of y over the edges with l_to in
        W_h is at most R_p^h = remaining_budget[p];
      * safeguards (eq. 11): for every (q, W_q, B_q) in safeguards,
            sum_{l in W_q, l <  tau_h} committed_cost[l]
          + sum_{l in W_q, l >= tau_h} sum_ij lambda_il gamma_il delta_ij z_ijl
          <= (1 + eps) * B_q.

    lam, gamma : (nI, L) arrays; delta_ff: (nI, nJ); A: (P, L) 0/1.
    window     : the absolute 0-based intervals of W_h. x and z are keyed by
                 these absolute l, so edge_of keeps real interval pairs.
    edges      : plan_a_edges(); y[p, k] is edge edges[p][k].
    start_site : optional {(p, l): site index} MIP start for x.
    norel_work : Gurobi NoRelHeurWork for this window (see
                 solve_rolling_horizon()).

    With window = 0..L-1, no carry_in, remaining_budget = m_p, no
    safeguards and norel_work = 180 this is exactly milp.build_spmp().
    """
    nI = lam.shape[0]
    nJ = delta_ff.shape[1]
    P = A.shape[0]
    W = list(window)
    tau = W[0]
    in_window = set(W)

    # objective coefficient w = lambda_il * gamma_il * delta_ij, (I, L, J)
    wgt = lam[:, :, None] * gamma[:, :, None] * delta_ff[:, None, :]

    mdl = gp.Model("ESTDH_T_window")
    milp.configure_reproducible_params(mdl, mip_gap=mip_gap)
    mdl.Params.NoRelHeurWork = norel_work
    # Relocation is handled by _solve_window_lexicographic(): an exact
    # second objective (phase 2) and/or a per-relocation penalty in phase 1
    # (relocation_penalty). milp's own _reloc_eps perturbation is unused.
    mdl._reloc_eps = 0.0

    x = mdl.addVars(P, nJ, W, vtype=GRB.BINARY, name="x")
    z = mdl.addVars(nI, nJ, W, vtype=GRB.CONTINUOUS,
                    lb=0.0, ub=1.0, name="z")

    # One base per ambulance and interval, available or not; an unavailable
    # ambulance serves nothing through the linking constraint below.
    for p in range(P):
        for l in W:
            mdl.addConstr(gp.quicksum(x[p, j, l] for j in range(nJ)) == 1)

    # Every demand node is served exactly once per interval.
    for i in range(nI):
        for l in W:
            mdl.addConstr(gp.quicksum(z[i, j, l] for j in range(nJ)) == 1)

    # Availability-weighted linking: node j can serve during interval l only
    # if an AVAILABLE ambulance is located there.
    occ = {
        (j, l): gp.quicksum(int(A[p, l]) * x[p, j, l] for p in range(P))
        for j in range(nJ) for l in W
    }
    for i in range(nI):
        for j in range(nJ):
            for l in W:
                mdl.addConstr(z[i, j, l] <= occ[j, l])

    # Plan-A relocation linkage over the edges entering W_h. When both ends
    # lie in W_h these are the same three rows milp.add_relocation_planA()
    # writes (eq:planA-y1, eq:planA-y2 and the reverse implication), so y
    # is exactly the physical move indicator.
    y_index = [(p, k) for p in range(P)
               for k, (_, l_to) in enumerate(edges[p]) if l_to in in_window]
    y = mdl.addVars(y_index, vtype=GRB.BINARY, name="y_planA")
    edge_of = {}
    for p, k in y_index:
        l_from, l_to = edges[p][k]
        edge_of[(p, k)] = (l_from, l_to)
        if l_from in in_window:
            for j in range(nJ):
                mdl.addConstr(x[p, j, l_from] - x[p, j, l_to] <= y[p, k])
                mdl.addConstr(x[p, j, l_to] - x[p, j, l_from] <= y[p, k])
                mdl.addConstr(y[p, k] <= 2 - x[p, j, l_from] - x[p, j, l_to])
        else:
            # Carry-forward: l_from < tau_h is already committed at site c.
            c = carry_in[p, l_from]
            mdl.addConstr(y[p, k] == 1 - x[p, c, l_to],
                          name=f"carry_in[{p},{k}]")

    # eq. (9): remaining relocation budget R_p^h over the edges entering W_h.
    for p in range(P):
        ks = [k for (pp, k) in y_index if pp == p]
        if ks:
            mdl.addConstr(gp.quicksum(y[p, k] for k in ks)
                          <= remaining_budget[p])

    travel_expr = gp.quicksum(
        wgt[i, l, j] * z[i, j, l]
        for i in range(nI) for j in range(nJ) for l in W)

    # eq. (11): one safeguard per earlier window that still holds
    # uncommitted intervals. Its committed part is a constant; its
    # remaining intervals all lie in W_h. The slack 1e-6 * B_q is Gurobi's
    # own feasibility tolerance: assignment rows hold only to 1e-6, so a
    # solved window can value a plan up to ~1e-6 * B below its exact cost.
    # With a smaller slack an eps = 0 safeguard can reject the very plan
    # that set it and leave the window infeasible.
    for q, W_q, B_q in safeguards:
        reopt = [l for l in W_q if l >= tau]
        if not set(reopt) <= in_window:
            raise RuntimeError(f"safeguard of window {q} reaches beyond W_h")
        fixed = sum(committed_cost[l] for l in W_q if l < tau)
        mdl.addConstr(
            fixed + gp.quicksum(wgt[i, l, j] * z[i, j, l]
                                for i in range(nI) for j in range(nJ)
                                for l in reopt)
            <= (1.0 + safeguard_eps) * B_q + max(1e-6, 1e-6 * abs(B_q)),
            name=f"safeguard_W{q}")

    mdl._travel_expr = travel_expr
    mdl._relocation_expr = y.sum()
    mdl._primary_mip_gap = float(mip_gap)
    mdl._edge_of = edge_of
    mdl.setObjective(travel_expr, GRB.MINIMIZE)

    if start_site:
        for (p, l), c in start_site.items():
            for j in range(nJ):
                x[p, j, l].Start = 1.0 if j == c else 0.0

    return mdl, x, y, z, edge_of


# ----------------------------------------------------------------------
# 4. The rolling horizon -- Algorithm 1, lines 5-18
# ----------------------------------------------------------------------
def _selected_site(x, p, l, nJ):
    chosen = [j for j in range(nJ) if x[p, j, l].X > 0.5]
    if len(chosen) != 1:
        raise RuntimeError(
            f"ambulance {p}, interval {l}: expected exactly one selected "
            f"base, found {len(chosen)}")
    return chosen[0]


def _solve_window_lexicographic(mdl, x, y, mip_gap, relocation_time_limit,
                                minimize_relocations=True,
                                relocation_penalty=0.0,
                                primary_time_limit=None,
                                no_move_warm_start=False,
                                warm_time_limit=None):
    """milp.optimize_response_then_min_relocations() with a capped phase 2:

      1. minimize response time to the MIP gap `mip_gap`;
      2. keep response time no worse than that incumbent and minimize the
         number of relocations exactly (MIPGap = 0), but for at most
         `relocation_time_limit` seconds -- the stop rule, 3600 s like the
         monolithic MILP's limit. If the limit stops it, the best count found
         (never worse than phase 1's, whose solution is the MIP start) is kept
         and the window is recorded as not proven minimal. None = no limit,
         i.e. exactly the monolithic helper;
      3. fix the chosen placement and recover its response objective.

    minimize_relocations=False skips phase 2: the window keeps phase 1's
    placement (still within the budget R_p^h) and its relocation count is
    recorded as not proven minimal.

    relocation_penalty = eps > 0 makes phase 1 minimize
        sum lambda gamma delta z + eps * sum y,
    so a move that does not reduce response time is never free. eps is in
    the objective's units (expected call-minutes) per relocation. Phase 1's
    bound and gap then refer to this penalized objective, and the
    reported best bound / gap are stated for it as well; the reported
    objective is still the pure response time of the final placement.

    Sets the helper's _reported_* attributes, and mdl._relocation_optimal is
    True iff phase 2 proved the minimum. Returns False if phase 1 found no
    solution."""
    travel_expr = mdl._travel_expr
    relocation_expr = mdl._relocation_expr
    original = {name: float(getattr(mdl.Params, name))
                for name in ("MIPGap", "MIPGapAbs", "NoRelHeurWork", "TimeLimit")}
    total_runtime = 0.0
    mdl._primary_time_limited = False
    try:
        # Optional warm start: the best plan of this window without any
        # relocation (y = 0), used as the MIP start of phase 1.
        if no_move_warm_start:
            no_moves = mdl.addConstr(relocation_expr <= 0, name="warm_no_moves")
            mdl.setObjective(travel_expr, GRB.MINIMIZE)
            mdl.Params.MIPGap = mip_gap
            if warm_time_limit is not None:
                mdl.Params.TimeLimit = warm_time_limit
            print("[lex ] warm start: best plan without relocations "
                  f"(target gap={mip_gap:.2%})")
            mdl.optimize()
            total_runtime += float(mdl.Runtime)
            warm = [v.X for v in mdl.getVars()] if mdl.SolCount else None
            mdl.remove(no_moves)
            mdl.update()
            if warm is not None:
                for var, val in zip(mdl.getVars(), warm):
                    var.Start = val
            mdl.Params.TimeLimit = original["TimeLimit"]

        # Phase 1: primary response-time solve (optionally with a small
        # per-relocation penalty).
        if relocation_penalty > 0:
            mdl.setObjective(travel_expr + relocation_penalty * relocation_expr,
                             GRB.MINIMIZE)
            print(f"[lex ] phase 1/3: minimize response time + "
                  f"{relocation_penalty:g} * relocations (target gap={mip_gap:.2%})")
        else:
            mdl.setObjective(travel_expr, GRB.MINIMIZE)
            print(f"[lex ] phase 1/3: minimize response time (target gap={mip_gap:.2%})")
        mdl.Params.MIPGap = mip_gap
        if primary_time_limit is not None:
            mdl.Params.TimeLimit = primary_time_limit
        mdl.optimize()
        mdl.Params.TimeLimit = original["TimeLimit"]
        total_runtime += float(mdl.Runtime)
        if mdl.SolCount == 0:
            mdl._reported_runtime = total_runtime
            mdl._reported_status = int(mdl.Status)
            return False
        primary_upper = float(travel_expr.getValue())
        primary_bound = float(mdl.ObjBound)
        primary_status = int(mdl.Status)
        primary_runtime = float(mdl.Runtime)
        if float(mdl.MIPGap) > mip_gap + 1e-8:
            if primary_time_limit is None or mdl.Status != GRB.TIME_LIMIT:
                raise RuntimeError(
                    f"primary response solve stopped at gap={mdl.MIPGap:.4%}, "
                    f"above the required {mip_gap:.4%}")
            mdl._primary_time_limited = True
            print(f"[lex ] phase 1 stopped by its {primary_time_limit:g} s limit "
                  f"at gap={mdl.MIPGap:.4%}; the gap is reported")
        cap_tol = max(1e-6, 1e-9 * max(1.0, abs(primary_upper)))
        for var in mdl.getVars():
            var.Start = var.X

        # Phase 2: minimize physical relocations, exact up to the time limit.
        if minimize_relocations:
            mdl.addConstr(travel_expr <= primary_upper + cap_tol,
                          name="lex_response_cap")
            mdl.setObjective(relocation_expr, GRB.MINIMIZE)
            mdl.Params.MIPGap = 0.0
            mdl.Params.MIPGapAbs = 0.0
            mdl.Params.NoRelHeurWork = 0.0
            if relocation_time_limit is not None:
                mdl.Params.TimeLimit = relocation_time_limit
            print(f"[lex ] phase 2/3: minimize relocations while response <= "
                  f"{primary_upper + cap_tol:.6f} (time limit "
                  f"{relocation_time_limit if relocation_time_limit is not None else 'none'} s)")
            mdl.optimize()
            total_runtime += float(mdl.Runtime)
            relocation_runtime = float(mdl.Runtime)
            relocation_optimal = mdl.Status == GRB.OPTIMAL
            if mdl.SolCount == 0 or not (relocation_optimal
                                         or mdl.Status == GRB.TIME_LIMIT):
                raise RuntimeError(
                    f"relocation phase ended with status {mdl.Status} and no "
                    "usable incumbent")
            mdl.Params.TimeLimit = original["TimeLimit"]
        else:
            # Keep phase 1's placement as it is.
            print("[lex ] phase 2/3: skipped (minimize_relocations=False)")
            relocation_runtime = 0.0
            relocation_optimal = False
        relocations = int(round(sum(v.X for v in y.values())))

        # Phase 3: keep the chosen placement and recover its nearest-
        # assignment response objective.
        for var in x.values():
            chosen = int(var.X > 0.5)
            var.LB = chosen
            var.UB = chosen
            var.Start = chosen
        mdl.setObjective(travel_expr, GRB.MINIMIZE)
        mdl.Params.MIPGap = 0.0
        mdl.Params.MIPGapAbs = 0.0
        print("[lex ] phase 3/3: fix the placement and recover its response "
              "objective")
        mdl.optimize()
        total_runtime += float(mdl.Runtime)
        cleanup_runtime = float(mdl.Runtime)
        if mdl.SolCount == 0 or mdl.Status != GRB.OPTIMAL:
            raise RuntimeError("fixed-placement response cleanup did not solve")

        final_travel = float(travel_expr.getValue())
        if int(round(sum(v.X for v in y.values()))) != relocations:
            raise RuntimeError("relocation count changed during response cleanup")
        response_cap = primary_upper + cap_tol
        numerical_tol = max(1e-5, 1e-8 * max(1.0, abs(response_cap)))
        if final_travel > response_cap + numerical_tol:
            raise RuntimeError(
                f"final response {final_travel:.8f} violates its cap "
                f"{response_cap:.8f}")
        # With a relocation penalty the phase-1 bound bounds the penalized
        # objective, so it is compared with (and the gap stated for) the
        # final placement's penalized value; with eps = 0 both are the
        # response time.
        final_primary = final_travel + relocation_penalty * relocations
        if primary_bound > final_primary + numerical_tol:
            raise RuntimeError(
                f"saved primary lower bound {primary_bound:.8f} exceeds the "
                f"final feasible primary objective {final_primary:.8f}")

        # The phase-1 bound remains a valid lower bound for the primary
        # problem; the phase-2/3 restricted-model bounds do not.
        mdl._reported_objective = final_travel
        mdl._reported_best_bound = primary_bound
        mdl._reported_mip_gap = max(0.0, (final_primary - primary_bound) / max(
            abs(final_primary), 1e-10))
        mdl._reported_runtime = total_runtime
        mdl._reported_status = primary_status
        mdl._primary_runtime = primary_runtime
        mdl._relocation_runtime = relocation_runtime
        mdl._cleanup_runtime = cleanup_runtime
        mdl._minimum_relocations = relocations
        mdl._relocation_optimal = relocation_optimal
        reloc_note = ("proven minimal" if relocation_optimal
                      else "best within the time limit" if minimize_relocations
                      else f"penalized, eps={relocation_penalty:g}"
                      if relocation_penalty > 0 else "not minimized")
        print(f"[lex ] relocations={relocations} ({reloc_note}); "
              f"final response objective={final_travel:.6f}; "
              f"total solve time={total_runtime:.2f}s")
        return True
    finally:
        for name, value in original.items():
            setattr(mdl.Params, name, value)


def _plan_interval_costs(lam, gamma, delta_ff, A, site_at, W):
    """Exact cost of a placement in every interval l of W: each demand node
    goes to the nearest site holding an AVAILABLE ambulance -- the
    assignment the window model's z describes, and the rule of
    evaluate_global_dispatch(). Computed exactly rather than read from z.X,
    whose rows Gurobi meets only to its feasibility tolerance (z = 0.9999993
    occurs), so B_h, the committed costs and the reported Z all agree."""
    P = A.shape[0]
    cost = {}
    for l in W:
        active = sorted({site_at[p, l] for p in range(P) if A[p, l] == 1})
        cost[l] = float((lam[:, l] * gamma[:, l]
                         * delta_ff[:, active].min(axis=1)).sum())
    return cost


def _window_mip_start(W, A, committed_site, provisional):
    """MIP start for a window h >= 1: the previous window's provisional
    plan on the overlap W_{h-1} \\ D_{h-1}, and 'stay at the last AVAILABLE
    location' on the newly added intervals. By eq. (10) it needs at most
    R_p^h relocations, and it reproduces the previous window's value on
    every active safeguard, so each window starts from a feasible
    incumbent."""
    tau = W[0]
    start = {}
    for p in range(A.shape[0]):
        last = committed_site[p, tau - 1]
        for l in range(tau - 1, -1, -1):
            if A[p, l] == 1:
                last = committed_site[p, l]
                break
        for l in W:
            site = provisional.get((p, l), last)
            start[p, l] = site
            if A[p, l] == 1:
                last = site
    return start


def solve_rolling_horizon(lam, gamma, delta_ff, A, m_p, windows, run_id,
                          mip_gap, safeguard_eps, relocation_time_limit=None,
                          minimize_relocations=True, relocation_penalty=0.0):
    """Algorithm 1, lines 5-18, over the whole system: roll the SPMP over
    `windows` (make_rolling_windows()) and commit D_h of every window. Each
    window is solved by _solve_window_lexicographic() with the given
    relocation_time_limit, minimize_relocations and relocation_penalty.

    lam, gamma : (nI, L); delta_ff: (nI, nJ); A: (P, L) 0/1; m_p: budgets.

    Returns a dict with
      traj            {p: [committed site index for every interval 0..L-1]}
      committed_edges one dict per Plan-A edge (p, k, l_from, l_to,
                      y_value, window), each committed -- and so deducted
                      from the budget -- exactly once (eq. 10)
      committed_cost  {l: exact cost of the committed plan at l (z-bar)}
      records         {h: milp.record_run() row of window h}
      window_rows     the rows of estdh_window_log.csv
      stats           per-window solver statistics
    """
    P, L = A.shape
    nJ = delta_ff.shape[1]
    edges = plan_a_edges(A, m_p)
    R = {p: m_p[p] for p in range(P)}             # R_p^1 = m_p     (line 5)
    committed_site = {}   # (p, l) -> site index, l already committed
    committed_cost = {}   # l -> exact cost of the committed plan (z-bar) at l
    committed_edges = []  # Plan-A edges whose destination l_to is committed
    provisional = {}      # (p, l) -> site, l in W_{h-1} \ D_{h-1}
    B = {}                # q -> reference objective B_q        (line 13)
    records, window_rows, stats = {}, [], []

    for win in windows:                                           # line 6
        h, tau, W, D = win["h"], win["tau"], win["W"], win["D"]  # lines 7-9
        in_W, in_D = set(W), set(D)

        # Line 10: the most recent committed location of each ambulance is
        # the predecessor state of every Plan-A edge that enters W_h.
        carry_in = {(p, l_from): committed_site[p, l_from]
                    for p in range(P)
                    for l_from, l_to in edges[p]
                    if l_to in in_W and l_from < tau}
        # Line 12: the safeguard (11) of every earlier window that still
        # holds uncommitted intervals; R holds the budgets R_p^h of (9).
        active = [(q, windows[q]["W"], B[q]) for q in range(h)
                  if windows[q]["W"][-1] >= tau]
        R_before = dict(R)

        # Lines 11-13: build and solve the SPMP over W_h.
        # NoRelHeurWork = 180 was tuned for the full-horizon model, whose
        # root relaxation is expensive. A window gets the share 180*|D_h|/L,
        # so all windows together get exactly the NoRel budget of one
        # full-horizon solve (a single window keeps 180). Without this, a
        # small window whose gap NoRel alone cannot close burns all 180
        # units although its root relaxation closes the gap at once.
        mdl, x, y, _, edge_of = build_window_spmp(
            lam, gamma, delta_ff, A, W, edges, carry_in, R, active,
            committed_cost, safeguard_eps, mip_gap,
            start_site=(_window_mip_start(W, A, committed_site, provisional)
                        if h > 0 else None),
            norel_work=(WINDOW_NOREL_WORK if WINDOW_NOREL_WORK is not None
                        else 180 * len(D) / L))
        milp.start_gurobi_log(mdl, run_id, method="estdh", window=h)
        _solve_window_lexicographic(
            mdl, x, y, mip_gap, relocation_time_limit,
            minimize_relocations, relocation_penalty,
            primary_time_limit=(FIRST_WINDOW_TIME_LIMIT
                                if h == 0 and FIRST_WINDOW_TIME_LIMIT is not None
                                else PRIMARY_TIME_LIMIT),
            no_move_warm_start=(NO_MOVE_WARM_START and h == 0
                                and any(R[p] > 0 for p in range(P))),
            warm_time_limit=PRIMARY_TIME_LIMIT)
        records[h] = milp.record_run(mdl, run_id, method="estdh", window=h)
        if mdl.SolCount == 0:
            mdl.dispose()
            raise RuntimeError(f"window {h}: no feasible solution")

        site_at = {(p, l): _selected_site(x, p, l, nJ)
                   for p in range(P) for l in W}
        # B_h: exact objective of this window's final incumbent -- the plan
        # whose look-ahead part the next window starts from.
        cost_W = _plan_interval_costs(lam, gamma, delta_ff, A, site_at, W)
        B[h] = sum(cost_W.values())
        for (p, k), (l_from, l_to) in edge_of.items():
            src = (committed_site[p, l_from] if l_from < tau
                   else site_at[p, l_from])
            moved = int(src != site_at[p, l_to])
            if abs(float(y[p, k].X) - moved) > 1e-5:
                raise RuntimeError(
                    f"window {h}: relocation mismatch for ambulance {p}, "
                    f"edge {l_from}->{l_to}: physical_move={moved}, "
                    f"y={y[p, k].X:.8f}")

        # Line 14: commit only the decisions of D_h.
        for (p, l), site in site_at.items():
            if l in in_D:
                committed_site[p, l] = site
        for l in D:
            committed_cost[l] = cost_W[l]

        # Lines 15-17, eq. (10): deduct only the relocations whose
        # destination interval was committed; look-ahead moves stay
        # provisional and are re-decided by the next window.
        n_moves = 0
        for (p, k), (l_from, l_to) in sorted(edge_of.items()):
            if l_to not in in_D:
                continue
            moved = int(committed_site[p, l_from] != committed_site[p, l_to])
            committed_edges.append({"p": p, "k": k, "l_from": l_from,
                                    "l_to": l_to,
                                    "y_value": int(round(y[p, k].X)),
                                    "window": h})
            R[p] -= moved
            n_moves += moved
            if R[p] < 0:
                raise RuntimeError(
                    f"window {h}: ambulance {p} overspent its remaining "
                    "relocation budget")
        provisional = {key: site for key, site in site_at.items()
                       if key[1] not in in_D}

        stats.append({
            "best_bound": float(mdl._reported_best_bound),
            "mip_gap": float(mdl._reported_mip_gap),
            "runtime_s": float(mdl._reported_runtime),
            "relocation_optimal": bool(mdl._relocation_optimal),
            "primary_time_limited": bool(mdl._primary_time_limited),
            "primary_runtime_s": float(mdl._primary_runtime),
            "relocation_runtime_s": float(mdl._relocation_runtime),
            "cleanup_runtime_s": float(mdl._cleanup_runtime),
        })
        window_rows.append({
            "window": h,
            "W_h": f"{W[0]}-{W[-1]}",
            "D_h": f"{D[0]}-{D[-1]}",
            "active_safeguards": ";".join(f"W{q}" for q, _, _ in active),
            "reference_objective_B": round(B[h], 6),
            "committed_cost": round(sum(committed_cost[l] for l in D), 6),
            "committed_relocations": n_moves,
            "relocation_proven": stats[-1]["relocation_optimal"],
            "remaining_budget_before": ";".join(
                f"amb_{p}={R_before[p]}" for p in range(P)),
            "remaining_budget_after": ";".join(
                f"amb_{p}={R[p]}" for p in range(P)),
            "status": records[h]["status"],
            "mip_gap": round(stats[-1]["mip_gap"], 6),
            "primary_time_limited": stats[-1]["primary_time_limited"],
            "runtime_s": round(stats[-1]["runtime_s"], 3),
        })
        print(f"[window {h}] W={W[0]}-{W[-1]} D={D[0]}-{D[-1]}  "
              f"safeguards={[q for q, _, _ in active]}  B={B[h]:.2f}  "
              f"gap={stats[-1]['mip_gap']:.2%}  "
              f"runtime={stats[-1]['runtime_s']:.1f}s  "
              f"committed relocations={n_moves}"
              f"{'' if stats[-1]['relocation_optimal'] else ' (time-limited)' if minimize_relocations else ' (penalized)' if relocation_penalty > 0 else ' (not minimized)'}  "
              f"R={[R[p] for p in range(P)]}")
        mdl.dispose()

    # Every Plan-A edge was committed -- hence deducted from the budget --
    # exactly once, the induction behind Proposition 5.1.
    committed_keys = [(e["p"], e["k"]) for e in committed_edges]
    all_keys = {(p, k) for p in range(P) for k in range(len(edges[p]))}
    if (len(committed_keys) != len(set(committed_keys))
            or set(committed_keys) != all_keys):
        raise RuntimeError(
            "committed Plan-A edges do not cover every edge exactly once")

    traj = {p: [committed_site[p, l] for l in range(L)] for p in range(P)}
    return {"traj": traj, "committed_edges": committed_edges,
            "committed_cost": committed_cost, "records": records,
            "window_rows": window_rows, "stats": stats}


# ----------------------------------------------------------------------
# 5. Reports of the committed plan
# ----------------------------------------------------------------------
def export_reports(traj, committed_edges, site_ids, zips, gamma, delta_ff,
                   A, m_p, outdir):
    """Write the committed plan's reports:

    estdh_ambulance_trajectory.csv      service view: CLUSTER_ID per interval,
                                         blank while unavailable -- the
                                         input of compute_global_tt_table()
    estdh_ambulance_base_trajectory.csv base view: every interval
    estdh_demand_assignments.csv        nearest AVAILABLE occupied site per
                                         (interval, demand node), i.e. the
                                         dispatch rule of
                                         evaluate_global_dispatch()
    estdh_relocation_ledger.csv         the monolithic Plan-A accounting, one
                                         row per edge, plus the window whose
                                         D_h committed it

    Returns the service-view trajectory DataFrame."""
    os.makedirs(outdir, exist_ok=True)
    P, L = A.shape
    is_avail = lambda p, l: bool(A[p, l])
    labels = [f"amb_{p}" for p in range(P)]

    # Service trajectory and base trajectory.
    tdf = pd.DataFrame(
        {str(l): [(int(site_ids[traj[p][l]]) if is_avail(p, l) else "")
                  for p in range(P)] for l in range(L)},
        index=labels,
    )
    tdf.index.name = "ambulance"
    tdf.to_csv(os.path.join(outdir, "estdh_ambulance_trajectory.csv"))

    bdf = pd.DataFrame(
        {str(l): [int(site_ids[traj[p][l]]) for p in range(P)]
         for l in range(L)},
        index=labels,
    )
    bdf.index.name = "ambulance"
    bdf.to_csv(os.path.join(outdir, "estdh_ambulance_base_trajectory.csv"))

    # Demand report: nearest available occupied site.
    rows = []
    for l in range(L):
        at_node = {}
        for p in range(P):
            if is_avail(p, l):
                at_node.setdefault(traj[p][l], []).append(f"amb_{p}")
        active = list(at_node.keys())
        for i in range(len(zips)):
            j = min(active, key=lambda jj: delta_ff[i, jj])
            rows.append({
                "hour": l,
                "demand_MODZCTA": zips[i],
                "assigned_node_CLUSTER_ID": int(site_ids[j]),
                "ambulances_at_node": ";".join(at_node[j]),
                "freeflow_min": round(float(delta_ff[i, j]), 3),
                "congestion_gamma": round(float(gamma[i, l]), 3),
                "travel_time_min": round(float(gamma[i, l] * delta_ff[i, j]), 3),
            })
    pd.DataFrame(rows).to_csv(
        os.path.join(outdir, "estdh_demand_assignments.csv"), index=False
    )

    # Relocation ledger: one row per committed Plan-A edge.
    ledger_rows = []
    for p in range(P):
        edges_p = sorted((e for e in committed_edges if e["p"] == p),
                         key=lambda e: e["k"])
        used = 0
        budget = m_p[p]
        for e in edges_p:
            l_from, l_to = e["l_from"], e["l_to"]
            a, b = traj[p][l_from], traj[p][l_to]
            moved = int(a != b)
            y_value = e["y_value"]
            if y_value != moved:
                raise RuntimeError(
                    f"relocation mismatch for ambulance {p}, "
                    f"{l_from}->{l_to}: move={moved}, y={y_value}")
            event = "relocate" if moved else "stay"
            used += moved
            ledger_rows.append({
                "ambulance": f"amb_{p}",
                "transition": f"{l_from}->{l_to}",
                "unavailable_intervals_skipped": l_to - l_from - 1,
                "from_node": int(site_ids[a]),
                "to_node": int(site_ids[b]),
                "event": event,
                "y_model_value": y_value,
                "relocations_used_cum": used,
                "relocations_remaining": budget - used,
                "committed_window": e["window"],
            })
        # Proposition 5.1: the assembled plan respects the original m_p.
        if used > budget:
            raise RuntimeError(
                f"ambulance {p}: {used} committed relocations exceed its "
                f"budget m_p={budget}")
    pd.DataFrame(ledger_rows).to_csv(
        os.path.join(outdir, "estdh_relocation_ledger.csv"), index=False
    )
    print(f"[out ] reports -> {outdir}")
    return tdf


# ----------------------------------------------------------------------
# 6. Objective of the committed plan -- Algorithm 1, lines 20-21
# ----------------------------------------------------------------------
def compute_global_tt_table(traj_df, gamma, delta_ff, site_ids, L):
    """tt[i,l] = gamma[i,l] * delta_ff[i, nearest AVAILABLE site at l],
    under the committed (re)location plan traj_df -- the same "fix the
    plan, dispatch every demand node to its nearest available ambulance"
    rule evaluate_global_dispatch() sums into a single objective. Exposed
    separately so anything that needs the fixed deployment's per-(i, l)
    travel time (e.g. a replication-testing Monte Carlo sim, mirroring
    replication testing.py's compute_tt_table() for the monolithic MILP)
    can reuse it without re-deriving the same logic.

    traj_df: estdh_ambulance_trajectory.csv (ambulance ids as the index,
    interval columns "0".."L-1", blank cell = that ambulance is unavailable
    this interval, exactly export_reports()'s "service view" convention --
    a blank cell already means "unavailable", so no separate availability
    matrix is needed here)."""
    site_to_j = {int(cid): j for j, cid in enumerate(site_ids)}
    nI = gamma.shape[0]
    tt = np.zeros((nI, L))

    for l in range(L):
        col = str(l)
        active_js = {site_to_j[int(float(cell))] for cell in traj_df[col]
                    if not (pd.isna(cell) or str(cell).strip() == "")}
        if not active_js:
            raise ValueError(
                f"compute_global_tt_table: no available ambulance anywhere "
                f"at interval {l} -- milp.load_availability() rejects such "
                "a matrix, so the trajectory itself is wrong.")
        active_js = list(active_js)
        for i in range(nI):
            best_j = min(active_js, key=lambda j: delta_ff[i, j])
            tt[i, l] = gamma[i, l] * delta_ff[i, best_j]
    return tt


def evaluate_global_dispatch(traj_df, lam, gamma, delta_ff, site_ids, L):
    """Algorithm 1, lines 20-21: fix the committed (re)location plan x-hat
    and assign EVERY demand node to its nearest AVAILABLE ambulance
    location (see compute_global_tt_table for the per-(i, l) rule). No MILP
    needed: uncapacitated nearest-site assignment is just an argmin per
    (i, l). The window models use the same dispatch rule, so this equals
    the sum of the committed window costs up to solver tolerance; it is the
    reported objective Z because it is exact.

    Returns (weighted_travel_time Z, avg_response_min)."""
    tt = compute_global_tt_table(traj_df, gamma, delta_ff, site_ids, L)
    total_wtt = float((lam[:, :L] * tt).sum())
    total_calls = float(lam[:, :L].sum())
    return total_wtt, total_wtt / total_calls


# ----------------------------------------------------------------------
# 7. Logging -- estdh_t_run_log.csv + one row in summary_results.csv
# ----------------------------------------------------------------------
_RUN_LOG_COLUMNS = (
    "timestamp", "run_id", "P", "L", "relocation_budget_total",
    "commit_intervals_o", "lookahead_intervals_v", "safeguard_eps",
    "windows", "objective", "avg_response_time_min", "best_bound", "mip_gap",
    "max_window_mip_gap", "solve_runtime_s", "primary_runtime_s",
    "relocation_runtime_s", "cleanup_runtime_s", "global_eval_runtime_s",
    "total_relocations_used", "relocation_optimal", "relocation_time_limit_s",
    "relocation_windows_proven", "expected_total_calls",
)


def _round_or_blank(value, ndigits):
    """round() that leaves a not-applicable metric (None) blank in a CSV."""
    return "" if value is None else round(value, ndigits)


def _append_csv_row(out, row, columns):
    """Append one complete, name-aligned CSV row."""
    columns = tuple(columns)
    unexpected = set(row) - set(columns)
    if unexpected:
        raise RuntimeError(
            f"unexpected columns for {out}: {sorted(unexpected)}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    write_header = not os.path.isfile(out) or os.path.getsize(out) == 0
    with open(out, "a", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(
            dst, fieldnames=columns, lineterminator="\n")
        if write_header:
            writer.writeheader()
        writer.writerow({column: row.get(column, "") for column in columns})


def log_rolling_horizon_run(run_id, P, L, m_p, sol, global_runtime_s,
                            expected_total_calls, commit_intervals,
                            lookahead_intervals, safeguard_eps,
                            relocation_time_limit=None, out=None):
    """Appends one row to estdh_t_run_log.csv -- a file of its own, not the
    spatial ESTDH's estdh_run_log.csv, because the columns differ.
    objective / avg_response_time_min are the exact nearest-available
    dispatch of the committed plan (evaluate_global_dispatch), i.e. the
    paper's Z and T-bar. best_bound / mip_gap are filled only for a single
    full-horizon window: a rolling-horizon plan has no valid lower bound,
    each window's bound being conditional on the decisions committed before
    it. max_window_mip_gap is the largest terminal gap of any window."""
    out = out or os.path.join(OUTDIR, "estdh_t_run_log.csv")
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "P": P,
        "L": L,
        "relocation_budget_total": sum(m_p),
        "commit_intervals_o": commit_intervals,
        "lookahead_intervals_v": lookahead_intervals,
        "safeguard_eps": safeguard_eps,
        "windows": sol["windows"],
        "objective": round(sol["objective"], 3),
        "avg_response_time_min": round(sol["avg_response_time_min"], 3),
        "best_bound": _round_or_blank(sol["best_bound"], 3),
        "mip_gap": _round_or_blank(sol["mip_gap"], 5),
        "max_window_mip_gap": round(sol["max_window_mip_gap"], 5),
        "solve_runtime_s": round(sol["runtime_s"], 2),
        "primary_runtime_s": round(sol["primary_runtime_s"], 2),
        "relocation_runtime_s": round(sol["relocation_runtime_s"], 2),
        "cleanup_runtime_s": round(sol["cleanup_runtime_s"], 2),
        "global_eval_runtime_s": round(global_runtime_s, 4),
        "total_relocations_used": sol["total_relocations"],
        "relocation_optimal": sol["relocation_optimal"],
        "relocation_time_limit_s": ("" if relocation_time_limit is None
                                    else relocation_time_limit),
        "relocation_windows_proven": sol["relocation_windows_proven"],
        "expected_total_calls": round(expected_total_calls, 2),
    }
    _append_csv_row(out, row, _RUN_LOG_COLUMNS)
    print(f"[out ] run logged -> {out}")
    return row


def _migrate_header_if_needed(out, new_columns):
    """Extend an append-only CSV schema with new trailing columns.

    This helper is only for files such as summary_results.csv whose existing
    columns never move or change meaning. If `out` is missing any
    `new_columns`, rewrite it with those columns added (blank for existing
    rows). This only needs to run once per new column; after that,
    test.record_run()'s own (unchanged, shorter) rows keep appending
    correctly under the wider header: pandas fills a short row's
    trailing columns with NaN by position, since new columns are always
    added at the END and the leading columns' order never changes
    (verified: pd.read_csv on a header with 5 cols and a data row with
    only 3 fills the 2 trailing cells with NaN, not a parse error)."""
    if not os.path.isfile(out):
        return
    # keep_default_na=False: record_run()/record_estdh_total() write the
    # literal string "NA" for zone/window on non-per-zone rows -- pandas'
    # default NA-token list otherwise silently reads that "NA" as a real
    # missing value, upcasting the whole (otherwise-integer) zone column
    # to float (1 -> 1.0) the moment ANY row in it is "NA".
    existing = pd.read_csv(out, keep_default_na=False, na_values=[""])
    missing = [c for c in new_columns if c not in existing.columns]
    if not missing:
        return
    for c in missing:
        existing[c] = pd.NA
    existing.to_csv(out, index=False)


def record_estdh_total(run_id, window_records, objective, best_bound=None,
                       global_objective=None, global_runtime_s=None, out=None):
    """Aggregates every window's milp.record_run() row (window_records:
    {h: row}) into one 'estdh_total' row, appended to the SAME
    logs/summary_results.csv record_run() writes to. Adds two columns AT
    THE END beyond record_run()'s own fixed 10-column schema --
    global_objective, global_runtime_s -- so the exact re-evaluated number
    sits right next to the per-window and monolithic rows in the same
    file. test.record_run() itself is untouched; _migrate_header_if_needed()
    makes room for the 2 new columns the first time this runs against an
    existing file.

    objective is the committed plan's objective, each interval counted once
    (summing the window objectives would double-count look-ahead
    intervals). best_bound/mip_gap are filled only for a single full-horizon
    window; otherwise they are blank."""
    out = out or os.path.join(milp.LOGDIR, "summary_results.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if any(r["objective"] is None for r in window_records.values()):
        raise RuntimeError(
            "record_estdh_total: at least one window had no incumbent")
    aggregate_gap = (None if best_bound is None else max(
        0.0, (objective - best_bound) / max(abs(objective), 1e-10)))

    all_optimal = all(r["status"] == "OPTIMAL"
                      for r in window_records.values())
    row = {
        "run_id": run_id,
        "method": "estdh_total",
        "zone": "NA",
        "window": "NA",
        "objective": round(objective, 6),
        "best_bound": _round_or_blank(best_bound, 6),
        "mip_gap": _round_or_blank(aggregate_gap, 6),
        "runtime": round(sum(r["runtime"] for r in window_records.values()), 3),
        "status": "OPTIMAL" if all_optimal else "MIXED:" + ",".join(
            f"W{h}={r['status']}" for h, r in window_records.items()),
        "sol_count": min(r["sol_count"] for r in window_records.values()),
        "global_objective": round(global_objective, 6) if global_objective is not None else "",
        "global_runtime_s": round(global_runtime_s, 4) if global_runtime_s is not None else "",
    }
    _migrate_header_if_needed(out, ["global_objective", "global_runtime_s"])
    df = pd.DataFrame([row])
    df.to_csv(out, mode="a", header=not os.path.isfile(out), index=False)
    print(f"[out ] estdh_total logged -> {out}")
    return row


# ----------------------------------------------------------------------
# 8. Main driver
# ----------------------------------------------------------------------
def run_estdh(P, m_p, availability_csv=None, bases_csv=None, distance_csv=None,
              L=None, mip_gap=0.01, run_id=None, commit_intervals=4,
              lookahead_intervals=4, safeguard_eps=0.01,
              relocation_time_limit=3600, minimize_relocations=True,
              relocation_penalty=0.0):
    """Safeguarded look-ahead rolling horizon over the whole system, no
    districts (see module docstring). availability_csv defaults to the
    exogenous availability_A_plus60.csv (90 ambulances) next to this
    script. bases_csv/
    distance_csv default to the full 300-site pool; pass a matching
    (bases_csv, distance_csv) DOE pair (see doe_cell_to_files.csv) to run
    against a coarser candidate-site set instead -- see load_sites /
    load_delta for why they must be passed together.
    commit_intervals (o), lookahead_intervals (v) and safeguard_eps (eps)
    set the rolling horizon (make_rolling_windows()); commit_intervals >= L
    solves the single full-horizon window, i.e. the monolithic MILP.
    relocation_time_limit caps each window's exact relocation minimization
    in seconds (see _solve_window_lexicographic(); None = exact).
    minimize_relocations=False skips that minimization; relocation_penalty
    (eps, call-minutes per relocation, default 0) adds eps * relocations
    to every window's phase-1 objective."""
    run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    availability_csv = availability_csv or os.path.join(SCRIPT_DIR, "availability_A_plus60.csv")
    if (bases_csv is None) != (distance_csv is None):
        raise ValueError("bases_csv and distance_csv must be given together "
                         "(or both left as None for the full 300-site pool)")
    if len(m_p) != P:
        raise ValueError(f"m_p has {len(m_p)} budgets for P={P} ambulances")
    if safeguard_eps < 0:
        raise ValueError(f"safeguard_eps must be >= 0, got {safeguard_eps!r}")
    if relocation_time_limit is not None and relocation_time_limit <= 0:
        raise ValueError("relocation_time_limit must be positive or None, got "
                         f"{relocation_time_limit!r}")

    zips, dlon, dlat, lam = milp.load_lambda()
    L = L or lam.shape[1]
    gamma = milp.load_gamma(zips=zips, L=L)
    site_ids, slon, slat = load_sites(bases_csv)
    delta_ff = load_delta(zips, site_ids, distance_csv)
    A = milp.load_availability(availability_csv, P=P, L=L)[:, :L]

    windows = make_rolling_windows(L, commit_intervals, lookahead_intervals)
    print(f"[rolling] o={commit_intervals} committed + v={lookahead_intervals} "
          f"look-ahead intervals, eps={safeguard_eps}: H={len(windows)} "
          f"window(s) over L={L} intervals; P={P} ambulances, "
          f"{len(site_ids)} candidate sites, {len(zips)} demand nodes")

    rh = solve_rolling_horizon(lam[:, :L], gamma[:, :L], delta_ff, A, m_p,
                               windows, run_id, mip_gap, safeguard_eps,
                               relocation_time_limit, minimize_relocations,
                               relocation_penalty)
    traj_df = export_reports(rh["traj"], rh["committed_edges"], site_ids,
                             zips, gamma[:, :L], delta_ff, A, m_p, OUTDIR)
    pd.DataFrame(rh["window_rows"]).to_csv(
        os.path.join(OUTDIR, "estdh_window_log.csv"), index=False)

    # Algorithm 1, lines 20-21: fix x-hat and dispatch every demand node to
    # its nearest AVAILABLE ambulance -- the reported objective Z.
    t0 = time.perf_counter()
    objective, avg_response = evaluate_global_dispatch(
        traj_df, lam, gamma, delta_ff, site_ids, L)
    global_runtime_s = time.perf_counter() - t0
    # The committed per-interval costs were evaluated with the same rule, so
    # any difference beyond float round-off means a bookkeeping error.
    window_objective = float(sum(rh["committed_cost"].values()))
    if abs(objective - window_objective) > 1e-9 * max(1.0, abs(objective)):
        raise RuntimeError(
            f"committed window costs sum to {window_objective:.6f} but the "
            f"exact dispatch of the committed plan gives {objective:.6f}")

    stats = rh["stats"]
    single = len(windows) == 1
    sol = {
        "objective": objective,
        "avg_response_time_min": avg_response,
        # A window bound is conditional on the decisions committed before
        # it, so a rolling-horizon plan has no valid lower bound; only the
        # single full-horizon window keeps its bound.
        "best_bound": stats[0]["best_bound"] if single else None,
        "mip_gap": stats[0]["mip_gap"] if single else None,
        "max_window_mip_gap": max(st["mip_gap"] for st in stats),
        "windows_time_limited": sum(st["primary_time_limited"] for st in stats),
        "runtime_s": sum(st["runtime_s"] for st in stats),
        "primary_runtime_s": sum(st["primary_runtime_s"] for st in stats),
        "relocation_runtime_s": sum(st["relocation_runtime_s"]
                                    for st in stats),
        "cleanup_runtime_s": sum(st["cleanup_runtime_s"] for st in stats),
        "total_relocations": sum(e["y_value"] for e in rh["committed_edges"]),
        "relocation_optimal": all(st["relocation_optimal"] for st in stats),
        "relocation_windows_proven": sum(st["relocation_optimal"]
                                         for st in stats),
        "windows": len(windows),
    }
    total_calls = float(lam[:, :L].sum())
    print(f"[result] objective={objective:.2f}  avg_response={avg_response:.3f} min  "
          f"relocations={sol['total_relocations']}/{sum(m_p)}  "
          f"solve runtime={sol['runtime_s']:.1f}s over {len(windows)} window(s)")

    log_rolling_horizon_run(run_id, P, L, m_p, sol, global_runtime_s,
                            total_calls, commit_intervals,
                            lookahead_intervals, safeguard_eps,
                            (relocation_time_limit if minimize_relocations
                             else "skipped")
                            if relocation_penalty <= 0 else
                            f"{relocation_time_limit if minimize_relocations else 'skipped'}"
                            f"; penalty={relocation_penalty:g}")
    record_estdh_total(run_id, rh["records"], objective,
                       best_bound=sol["best_bound"],
                       global_objective=objective,
                       global_runtime_s=global_runtime_s)

    return {
        "run_id": run_id,
        "windows": windows,
        "commit_intervals": commit_intervals,
        "lookahead_intervals": lookahead_intervals,
        "safeguard_eps": safeguard_eps,
        "sol": sol,
        "global_objective": objective,
        "global_avg_response_min": avg_response,
        "global_runtime_s": global_runtime_s,
        # exposed so callers (e.g. a replication-testing script) can fix
        # THIS exact deployment and re-derive its own per-(i, l)
        # travel-time table via compute_global_tt_table() without
        # re-solving or re-loading data:
        "trajectory": traj_df,
        "lam": lam,
        "gamma": gamma,
        "delta_ff": delta_ff,
        "site_ids": site_ids,
        "zips": zips,
        "A": A,
        "L": L,
    }


if __name__ == "__main__":
    print("Running:", os.path.abspath(__file__))

    P = 90
    m_p = [10] * P                                     # relocation budgets

    # Example using the matching nJ=300 bases/distance pair. Both None would
    # fall back to the full 300-site pool instead.
    BASES_CSV = "Manhattan Ambulance Bases_nJ300.csv"
    DISTANCE_CSV = "Manhattan_ambulance_to_demand_theoreticaldistance_nJ300.csv"

    # Safeguarded look-ahead rolling horizon (paper Sec. 5.2, Algorithm 1).
    # With 30-minute intervals, o = 4 commits 2 h per iteration and v = 4
    # looks 2 h further ahead. COMMIT_INTERVALS >= L (48) = one
    # full-horizon window, i.e. the monolithic MILP.
    COMMIT_INTERVALS = 4       # o
    LOOKAHEAD_INTERVALS = 4    # v
    SAFEGUARD_EPS = 0.01       # epsilon of the safeguard constraints (11)
    # Stop rule: per-window cap, in seconds, on the exact relocation
    # minimization; None = prove the minimum in every window.
    RELOCATION_TIME_LIMIT = 3600
    # False = skip phase 2 (no relocation minimization); each window keeps
    # the phase-1 response-time solution, still within the budget m_p.
    MINIMIZE_RELOCATIONS = False
    # Per-relocation penalty eps in phase 1, in expected call-minutes:
    # minimize response time + eps * relocations. A move is then made only
    # if it saves more than eps; 0 = pure response time (moves are free).
    RELOCATION_PENALTY = 0.1

    result = run_estdh(P, m_p,
                       availability_csv=os.path.join(SCRIPT_DIR, "availability_A_plus60.csv"),
                       bases_csv=BASES_CSV, distance_csv=DISTANCE_CSV,
                       commit_intervals=COMMIT_INTERVALS,
                       lookahead_intervals=LOOKAHEAD_INTERVALS,
                       safeguard_eps=SAFEGUARD_EPS,
                       relocation_time_limit=RELOCATION_TIME_LIMIT,
                       minimize_relocations=MINIMIZE_RELOCATIONS,
                       relocation_penalty=RELOCATION_PENALTY)

    sol = result["sol"]
    print()
    print("=== ESTDH_T (look-ahead rolling horizon, no districts) summary ===")
    print("run_id:", result["run_id"])
    print("windows:", sol["windows"],
          f"(o={COMMIT_INTERVALS}, v={LOOKAHEAD_INTERVALS}, eps={SAFEGUARD_EPS})")
    print("objective (nearest-available dispatch of the committed plan):",
          result["global_objective"])
    print("avg response time (min):", result["global_avg_response_min"])
    if sol["best_bound"] is None:
        print("best bound / mip gap: n/a "
              "(a rolling-horizon plan has no valid lower bound)")
    else:
        print("best bound:", sol["best_bound"])
        print("mip gap:", f"{sol['mip_gap']:.2%}")
    print("maximum window mip gap:", f"{sol['max_window_mip_gap']:.2%}")
    print("total solve runtime (s, sum over windows):", sol["runtime_s"])
    print("total relocations:", sol["total_relocations"], "of", sum(m_p), "allowed")
    print("relocation count proven minimal in",
          f"{sol['relocation_windows_proven']}/{sol['windows']} windows")
