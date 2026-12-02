# -*- coding: utf-8 -*-
"""
ESTDH -- spatial-temporal decomposition heuristic for the SPMP (Version 2)
==========================================================================
Zones the candidate sites (CSLs) and demand nodes, equity-allocates the
fleet across zones, assigns specific ambulance IDs to zones, then solves
each zone's restricted SPMP with the safeguarded look-ahead rolling
horizon of paper Sec. 5.2 / Algorithm 1: iteration h optimizes a window
W_h of o + v intervals but commits only its first o intervals D_h; the
look-ahead part W_h \\ D_h stays provisional and is re-optimized by the
next window. The zonal model retains the monolithic availability and
relocation structure of the monolithic MILP and adds only the
deferred-assignment safeguard required by the spatial decomposition plus
the rolling-horizon rows (9)-(11) of the paper.

Pipeline:
  1. load_csl_and_zone() /
     load_demand_zone_map()       CLUSTER_ID -> Zone (site), MODZCTA -> Zone
                                   (demand). The site file and its zone
                                   column MUST be loaded together (one
                                   pass, one file) -- see the function
                                   docstring for why.
  2. zone_demand_share()          sum lambda_il within each zone / total
  3. allocate_facilities_equity() P_s per zone (tiny Gurobi ILP -- the
                                   boxed formulation: minimize the max
                                   share imbalance between P_s/P and each
                                   zone's demand share)
  4. expanded_csl_set()           J_s -> J_s^+ = J_s U {border_extra_k
                                   nearest EXTERNAL sites} per zone, so
                                   boundary demand can still reach a CSL
                                   just across the zone line (0 disables,
                                   i.e. pure same-zone-only J_s)
  5. assign_ambulances_to_zones() WHICH ambulance ids go to which zone;
                                   minimizes demand-weighted zone-periods
                                   without a locally available ambulance
  6. make_rolling_windows()       H = ceil(L/o) iterations; window h
                                   optimizes W_h = {tau_h..tau_h+o+v-1} and
                                   commits D_h = {tau_h..tau_h+o-1} (both
                                   clipped at the end of the horizon)
  7. solve_zone() x |zones|       the rolling horizon of ONE zone
                                   (Algorithm 1, lines 5-18): per window,
                                   build_zone_window_spmp() restricted to
                                   the zone's own demand/ambulance indices,
                                   its (possibly border-expanded) site
                                   indices and W_h, including deferred
                                   assignment, the last committed location
                                   carried forward, the remaining budget
                                   R_p^h (eq. 9) and every still-active
                                   safeguard (eq. 11); solve, record B_sh,
                                   commit D_h only, update R_p^{h+1}
                                   (eq. 10). Each window is logged via
                                   milp.start_gurobi_log/milp.record_run
                                   (method="estdh", zone=s, window=h)
  8. merge (_merge_zone_csv_*)    remap each zone's local amb_p labels
                                   back to global ambulance ids, concat
                                   into top-level estdh_*.csv reports
  9. log estdh_run_log.csv with the globally re-evaluated objective as
                                   the primary objective, while retaining
                                   the restricted zonal aggregate as a
                                   diagnostic; also write one
                                   "estdh_total" row in
                                   logs/summary_results.csv
 10. evaluate_global_dispatch()   fixes the merged (re)location plan and
                                   re-dispatches EVERY demand node to its
                                   nearest AVAILABLE ambulance across the
                                   WHOLE region, with NO zone restriction
                                   -- THIS is the fair number to compare
                                   against the monolithic MILP; logged to
                                   estdh_global_eval.csv
                                   (Algorithm 1, lines 20-21)

Temporal parameters (run_estdh keywords; paper notation in brackets):
  commit_intervals    [o >= 1]    intervals committed per iteration
  lookahead_intervals [v >= 0]    provisional look-ahead intervals
  safeguard_eps       [eps >= 0]  tolerance of the safeguards (11)
  commit_intervals >= L gives ONE full-horizon window per zone, i.e. the
  spatial-only Version 1 (the setting of the paper's current experiments,
  which keep all 48 intervals in a single window). v = 0 is the plain
  rolling horizon without look-ahead; no safeguard is then ever active.

INDEXING, paper <-> code: the paper numbers iterations h = 1..H and
intervals 1..L; here both are 0-based, so code window h is the paper's
iteration h+1, tau_h = h*o, and W_h / D_h hold 0-based interval indices
(the same "0".."L-1" interval columns every CSV report uses).

KNOWN RESTRICTIONS vs. the monolithic MILP (mitigated by border_extra_k >
0 and by the global re-evaluation step, but not eliminated): each zone's
SUBPROBLEM only ever serves its OWN demand nodes (z is never modeled for
another zone's demand there), so the relocation PLAN itself is still
computed under a spatial restriction -- only the final reported
objective (step 10) removes the dispatch-side restriction after the fact.
Likewise each window only sees W_h, so a committed decision anticipates
at most v intervals of future demand.

Data inputs:
  demand_matrix_ems_only_hourly.csv, gamma_by_type_zipcode_hour.csv,
  availability_A.csv                     (via the monolithic MILP helpers)
  demand_matrix_ems_only_hourly_zoned.csv      Field1(=MODZCTA) -> Zone (44 zips)

  The monolithic MILP helpers (milp.load_*, optimize_response_then_min_
  relocations, record_run, ...) come from test.py if it exists next to
  this script, else from 'monolithic milp .py' -- see _load_milp_helpers().

  Candidate sites + their zone assignment come from ONE file each run --
  bases_csv/distance_csv params to run_estdh() pick which (default: the
  full 300-site pool):
    bases_csv=None (default): Manhattan Ambulance Bases.csv (300 sites,
      via milp.load_csl()) for coordinates, paired with the SEPARATE
      Manhattan_Ambulance_Bases_Zoned.csv for CLUSTER_ID -> Zone (the
      full file was never itself given a Zone column); distance_csv=None
      -> Manhattan_ambulance_to_demand_theoreticaldistance.csv (via
      milp.load_delta_arcgis()).
    bases_csv="Manhattan Ambulance Bases_nJ{nJ}.csv" (one of the 7 DOE
      candidate-site subsets, nJ in {25,50,75,100,150,200,300}): this
      file ALREADY carries CLUSTER_ID/XCoord/YCoord AND Zone together
      (added earlier this project), so coordinates + zone both come from
      it directly; distance_csv must then be the MATCHING
      "Manhattan_ambulance_to_demand_theoreticaldistance_nJ{nJ}.csv"
      (see doe_cell_to_files.csv for the (P, q_p) <-> nJ pairing) --
      passing one without the other is an error (sites and distances
      would disagree on which CLUSTER_IDs exist).

Output (written to the configured experiment folder):
  estdh_zones/zone_{s}/...                    per-zone CSV reports of the
                                               COMMITTED plan, plus
                                               window_log.csv (one row per
                                               rolling window)
  estdh_ambulance_trajectory.csv,
  estdh_ambulance_base_trajectory.csv,
  estdh_demand_assignments.csv,
  estdh_relocation_ledger.csv                 merged, global ambulance ids;
                                               the ledger's committed_window
                                               column is the window h whose
                                               D_h committed the transition
  estdh_window_log.csv                        merged per-(zone, window) log:
                                               W_h, D_h, active safeguards,
                                               B_sh, R_p^h before/after
  estdh_run_log.csv                           one appended row per run;
                                               primary objective is the
                                               GLOBAL re-evaluation; also
                                               records o, v, eps and H
  estdh_global_eval.csv                       one appended row per run:
                                               restricted vs. GLOBAL
                                               objective (the latter is
                                               the fair one to compare
                                               against the monolithic
                                               MILP's run_log.csv)
  logs/run_{run_id}_estdh_zone_{s}_window_{h}.{log,lp,sol,prm}
                                               per-window solver artifacts
  logs/summary_results.csv                    per-window rows + one
                                               "estdh_total" row
                                               (also RESTRICTED)
"""

import csv
import importlib.util
import math
import os
import shutil
import stat
import tempfile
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

# A new folder for the rolling-horizon runs, so the spatial-only results
# already stored under "19 full availability ESTDH ..." are not overwritten.
OUTPUT_FOLDER = "19 ESTDH_T m(p)=3 p=15 qp=75 o=4 v=4"
OUTDIR = os.path.join(SCRIPT_DIR, OUTPUT_FOLDER)
os.makedirs(OUTDIR, exist_ok=True)

# The monolithic helpers own the Gurobi log/solution writer used by the
# zonal window models. Redirect it as well so every artifact from this
# ESTDH run is kept under the same experiment folder; its SCRIPT_DIR
# remains unchanged for inputs.
milp.LOGDIR = os.path.join(OUTDIR, "logs")


# ----------------------------------------------------------------------
# 1. Candidate sites + their zone, and the demand zone map
# ----------------------------------------------------------------------
def load_csl_and_zone(bases_csv=None):
    """Loads candidate site coordinates AND their zone assignment.
    MUST come from a mutually consistent pair (site coords, CLUSTER_ID ->
    Zone) -- loading zone from one file while solving over a DIFFERENT
    site file silently drops every site missing from the zone file's
    CLUSTER_ID set (each dropped site's CLUSTER_ID just never matches
    any zone, so it disappears from every zone's J_s with no error).

    bases_csv=None (default): the full 300-site pool -- coordinates via
      milp.load_csl() (Manhattan Ambulance Bases.csv), zone via the
      SEPARATE Manhattan_Ambulance_Bases_Zoned.csv (the full file itself
      was never given a Zone column).
    bases_csv="Manhattan Ambulance Bases_nJ{nJ}.csv": one of the 7 DOE
      candidate-site subsets -- already carries CLUSTER_ID/XCoord/YCoord
      AND Zone in the same file, so both come from it directly. Pass the
      MATCHING distance_csv to load_delta() (see doe_cell_to_files.csv).

    Returns (site_ids, slon, slat, site_zone)."""
    if bases_csv is None:
        site_ids, slon, slat = milp.load_csl()
        zone_path = milp.locate_data(
            "Manhattan_Ambulance_Bases_Zoned.csv", required_cols=["CLUSTER_ID", "Zone"])
    else:
        path = milp.locate_data(bases_csv, required_cols=["CLUSTER_ID", "XCoord", "YCoord"])
        df = pd.read_csv(path, encoding="utf-8-sig")
        site_ids = df["CLUSTER_ID"].tolist()
        slon, slat = df["XCoord"].values, df["YCoord"].values
        zone_path = path

    zb = pd.read_csv(zone_path, encoding="utf-8-sig")
    if "Zone" not in zb.columns:
        raise ValueError(f"{zone_path}: no Zone column -- zone it first "
                         "(see the notebook cell that adds Zone to the "
                         "DOE bases_nJ*.csv files)")
    site_zone = dict(zip(zb["CLUSTER_ID"].astype(int), zb["Zone"].astype(int)))
    print(f"[zone] {len(site_ids)} candidate sites (from "
          f"{os.path.basename(bases_csv) if bases_csv else 'full 300-site pool'}), "
          f"{len(site_zone)} zoned, {len(set(site_zone.values()))} zones")
    return site_ids, slon, slat, site_zone


def load_delta(zips, site_ids, distance_csv=None):
    """delta_ij (|I| x |J|) free-flow minutes. distance_csv=None ->
    milp.load_delta_arcgis() (the full 300-site OD file). Otherwise reads
    the given file directly -- MUST be the theoretical-distance file that
    matches whichever bases_csv was passed to load_csl_and_zone (same nJ,
    per doe_cell_to_files.csv), or the OD matrix won't align with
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
        "load_csl_and_zone (same nJ)?")
    return mat.to_numpy()


def load_demand_zone_map(demand_zoned_csv=None):
    """Returns {MODZCTA: zone}. demand_matrix_ems_only_hourly_zoned.csv
    has one junk row where ArcGIS echoed the original demand CSV's header
    as a fake data row (Field1 is the literal string "MODZCTA", not a
    zip) -- filtered out here, same as in the Data Process notebook."""
    demand_zoned_csv = demand_zoned_csv or milp.locate_data(
        "demand_matrix_ems_only_hourly_zoned.csv", required_cols=["Field1", "Zone"])
    dz = pd.read_csv(demand_zoned_csv, encoding="utf-8-sig")
    dz = dz[dz["Field1"].astype(str).str.isdigit()]
    demand_zone = dict(zip(dz["Field1"].astype(int), dz["Zone"].astype(int)))
    print(f"[zone] {len(demand_zone)} demand nodes, "
          f"{len(set(demand_zone.values()))} zones")
    return demand_zone


def zone_index_sets(zips, site_ids, site_zone, demand_zone):
    """Returns (N_s, J_s): dicts zone -> list of ARRAY indices (not ids)
    into zips / site_ids respectively."""
    zones = sorted(set(site_zone.values()))
    N_s = {s: [i for i, z in enumerate(zips) if demand_zone.get(int(z)) == s]
           for s in zones}
    J_s = {s: [j for j, cid in enumerate(site_ids) if site_zone.get(int(cid)) == s]
           for s in zones}
    for s in zones:
        if not N_s[s]:
            raise ValueError(f"zone {s} has no demand nodes")
        if not J_s[s]:
            raise ValueError(f"zone {s} has no candidate sites")
    return N_s, J_s


def expanded_csl_set(demand_idx, own_csl_idx, all_csl_idx, delta_ff, extra_k=10):
    """J_s^+ = J_s U {extra_k nearest EXTERNAL sites}, ranked by each
    external site's average free-flow distance to THIS zone's own demand
    nodes. Gives boundary demand a shot at a nearby CSL that happens to
    sit just across the zone line, at the cost of a slightly larger
    per-zone subproblem (own_csl_idx's own sites are never dropped).
    extra_k=0 (or no external sites left) returns own_csl_idx unchanged --
    pure Version 1 same-zone-only behavior."""
    own = set(own_csl_idx)
    external = [j for j in all_csl_idx if j not in own]
    if extra_k <= 0 or not external:
        return sorted(own)
    avg_dist = delta_ff[np.ix_(demand_idx, external)].mean(axis=0)
    nearest = np.argsort(avg_dist)[:extra_k]
    extra = [external[k] for k in nearest]
    return sorted(own.union(extra))


def zone_demand_share(lam, N_s, L):
    """demand_share[s] = sum_{i in N_s, l<L} lambda_il / sum_{i,l<L} lambda_il."""
    total = float(lam[:, :L].sum())
    return {s: float(lam[idx][:, :L].sum()) / total for s, idx in N_s.items()}


# ----------------------------------------------------------------------
# 2. Equity facility allocation -- P_s per zone
# ----------------------------------------------------------------------
def allocate_facilities_equity(P, demand_share):
    """min u  s.t.  sum_s P_s = P,  P_s >= 1 integer,
       demand_share[s] - P_s/P <= u,  P_s/P - demand_share[s] <= u,  all s.
    Tiny Gurobi ILP (len(demand_share) integer vars + 1 continuous) --
    solves instantly. Returns {zone: P_s}."""
    zones = sorted(demand_share)
    if P < len(zones):
        raise ValueError(f"P={P} < {len(zones)} zones -- every zone needs >= 1")

    m = gp.Model("equity_allocation")
    m.Params.OutputFlag = 0
    Ps = m.addVars(zones, vtype=GRB.INTEGER, lb=1, name="P_s")
    u = m.addVar(lb=0.0, name="u")
    m.addConstr(gp.quicksum(Ps[s] for s in zones) == P)
    for s in zones:
        m.addConstr(demand_share[s] - Ps[s] / P <= u)
        m.addConstr(Ps[s] / P - demand_share[s] <= u)
    m.setObjective(u, GRB.MINIMIZE)
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"equity allocation: solve status {m.Status}")
    result = {s: int(round(Ps[s].X)) for s in zones}
    u_val = u.X
    m.dispose()
    print(f"[equity] demand_share={ {s: round(v, 3) for s, v in demand_share.items()} }  "
          f"P_s={result}  (max share imbalance u={u_val:.4f})")
    return result


# ----------------------------------------------------------------------
# 3. Ambulance -> zone assignment -- WHICH ids, not just how many
# ----------------------------------------------------------------------
def assign_ambulances_to_zones(P_s, A, L, lam, N_s):
    """Assign specific ambulance ids to the equity determined zone sizes.

    Unlike the original version, local availability in every interval is
    NOT imposed as a hard feasibility requirement. Instead, u[s,l] marks a
    zone interval with no locally available ambulance. The assignment
    minimizes demand weighted exposure to such intervals. After the
    assignment is fixed, u[s,l] becomes the parameter b_sl used by the
    deferred assignment safeguard in each zonal SPMP.

    Returns
    -------
    assign : dict zone -> list of global ambulance indices
    b_sl   : dict (zone, interval) -> {0,1}
    """
    zones = sorted(P_s)
    P = A.shape[0]
    if sum(P_s.values()) != P:
        raise ValueError(f"sum(P_s)={sum(P_s.values())} != P={P}")

    mdl = gp.Model("ambulance_zone_assignment")
    mdl.Params.OutputFlag = 0

    w = mdl.addVars(P, zones, vtype=GRB.BINARY, name="w")
    u = mdl.addVars(zones, range(L), vtype=GRB.BINARY, name="u")

    # Each ambulance belongs to exactly one zone, and each zone receives
    # exactly the equity allocated number P_s.
    for p in range(P):
        mdl.addConstr(gp.quicksum(w[p, s] for s in zones) == 1)
    for s in zones:
        mdl.addConstr(gp.quicksum(w[p, s] for p in range(P)) == P_s[s])

    # u[s,l] = 1 is allowed when zone s has no locally available ambulance.
    # With a positive objective coefficient, u[s,l] is 0 whenever local
    # coverage is possible under the selected ambulance ids.
    for s in zones:
        for l in range(L):
            mdl.addConstr(
                gp.quicksum(int(A[p, l]) * w[p, s] for p in range(P))
                >= 1 - u[s, l]
            )

    # Demand in zone s during interval l. The tiny constant only breaks ties
    # in zero demand intervals in favor of fewer uncovered zone intervals.
    demand_sl = {
        (s, l): float(lam[N_s[s], l].sum())
        for s in zones for l in range(L)
    }
    mdl.setObjective(
        gp.quicksum((demand_sl[s, l] + 1e-9) * u[s, l]
                    for s in zones for l in range(L)),
        GRB.MINIMIZE,
    )
    mdl.optimize()

    if mdl.Status != GRB.OPTIMAL:
        raise RuntimeError(
            f"ambulance zone assignment failed with status {mdl.Status}"
        )

    assign = {
        s: sorted(p for p in range(P) if w[p, s].X > 0.5)
        for s in zones
    }

    # Compute b_sl from the fixed assignment. This is the parameter used in
    # the zonal deferred assignment constraint.
    b_sl = {}
    for s in zones:
        for l in range(L):
            b_sl[s, l] = int(sum(int(A[p, l]) for p in assign[s]) == 0)

    mdl.dispose()

    for s in zones:
        uncovered = [l for l in range(L) if b_sl[s, l] == 1]
        print(f"[assign] zone {s}: ambulances {assign[s]}  "
              f"deferred intervals={uncovered}")

    return assign, b_sl


# ----------------------------------------------------------------------
# 4. Per zone solve: safeguarded look-ahead rolling horizon (paper Sec. 5.2,
#    eqs. (9)-(11), Algorithm 1 lines 3-18), keeping the deferred
#    assignment safeguard of the spatial decomposition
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
    full-horizon window W_0 = D_0 = {0, ..., L-1} (spatial-only Version 1).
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


def plan_a_edges(A_s, m_s):
    """Full-horizon Plan-A edges of every local ambulance p: the pairs of
    CONSECUTIVE available intervals (t_k, t_{k+1}) of T_p = {l : A_pl = 1},
    i.e. exactly the edges milp.add_relocation_planA() links, so an
    unavailable stretch never consumes budget. A window models edge k of p
    iff its destination t_{k+1} lies in W_h (the paper's "l+1 in W_h" of
    eq. 9, restated over T_p); y[p, k] therefore means the same edge in
    every window. Returns {p: [(l_from, l_to), ...]}."""
    edges = {}
    for p in range(A_s.shape[0]):
        T_p = [l for l in range(A_s.shape[1]) if A_s[p, l] == 1]
        K_p = len(T_p)
        if K_p < 1:
            raise ValueError(
                f"facility {p} is not available in any interval (T_p is "
                "empty; the Definition in Sec. 6.1.4 needs K_p >= 1)")
        # Same warning as milp.add_relocation_planA(): never infeasible,
        # the budget is merely non-binding; m_p is left exactly as given.
        if m_s[p] > K_p - 1:
            print(f"[warn] facility {p}: m_p={m_s[p]} exceeds the structural "
                  f"maximum of {K_p - 1} relocations (K_p-1, with "
                  f"K_p={K_p} available intervals). eq:planA-budget will be "
                  f"non-binding for this facility; m_p is left as given.")
        edges[p] = list(zip(T_p[:-1], T_p[1:]))
    return edges


def build_zone_window_spmp(lam_s, gamma_s, delta_s, A_s, b_s, window, edges,
                           carry_in, remaining_budget, safeguards,
                           committed_cost, safeguard_eps, mip_gap,
                           start_site=None, norel_work=180):
    """Build the restricted zonal SPMP over (N_s, J_s^+, P_s, W_h) --
    Algorithm 1, lines 11-12.

    This is intentionally separate from the monolithic build_spmp(). The
    original SPMP is not modified. Over the intervals of W_h it keeps the
    availability-weighted linking constraint and the exact Plan-A
    relocation linkage, plus the spatial-decomposition change

        sum_j z_ijl + o_il = 1,     0 <= o_il <= b_sl,

    where b_sl is fixed before the zonal solve. No cost is attached to o_il.
    Hence o_il is only a feasibility device for intervals with no locally
    available ambulance and cannot substitute for relocation decisions.
    The rolling horizon adds:

      * carry-forward (line 10): a Plan-A edge (l_from, l_to) with l_to in
        W_h but l_from < tau_h starts from the COMMITTED site
        c = carry_in[p, l_from]; its indicator is then the exact move flag
        y = 1 - x[p, c, l_to], so a relocation from the last committed
        interval into W_h is charged in this window;
      * remaining budget (eq. 9): the sum of y over the edges with l_to in
        W_h is at most R_p^h = remaining_budget[p];
      * safeguards (eq. 11): for every (q, W_q, B_sq) in safeguards,
            sum_{l in W_q, l <  tau_h} committed_cost[l]
          + sum_{l in W_q, l >= tau_h} sum_ij lambda_il gamma_il delta_ij z_ijl
          <= (1 + eps) * B_sq.

    window     : the absolute 0-based intervals of W_h. x, z and o are keyed
                 by these absolute l, so edge_of keeps real interval pairs.
    edges      : plan_a_edges(); y[p, k] is edge edges[p][k].
    start_site : optional {(p, l): local site} MIP start for x.
    norel_work : Gurobi NoRelHeurWork for this window (see solve_zone()).

    With window = 0..L-1, no carry_in, remaining_budget = m_p, no
    safeguards and norel_work = 180 this is exactly the Version-1
    full-horizon zonal model.
    """
    nI = lam_s.shape[0]
    nJ = delta_s.shape[1]
    P_s_count = A_s.shape[0]
    W = list(window)
    tau = W[0]
    in_window = set(W)

    wgt = lam_s[:, :, None] * gamma_s[:, :, None] * delta_s[:, None, :]

    mdl = gp.Model("ESTDH_zone")
    milp.configure_reproducible_params(mdl, mip_gap=mip_gap)
    mdl.Params.NoRelHeurWork = norel_work
    # Relocation is handled as an exact second objective by
    # milp.optimize_response_then_min_relocations(), not an epsilon
    # perturbation of response time.
    mdl._reloc_eps = 0.0

    x = mdl.addVars(P_s_count, nJ, W, vtype=GRB.BINARY, name="x")
    z = mdl.addVars(nI, nJ, W, vtype=GRB.CONTINUOUS,
                    lb=0.0, ub=1.0, name="z")
    o = mdl.addVars(nI, W, vtype=GRB.CONTINUOUS,
                    lb=0.0, ub=1.0, name="o")

    # One planned standby location per ambulance and interval.
    for p in range(P_s_count):
        for l in W:
            mdl.addConstr(gp.quicksum(x[p, j, l] for j in range(nJ)) == 1)

    # Deferred assignment is available only in the preidentified intervals
    # with no locally available ambulance.
    for i in range(nI):
        for l in W:
            o[i, l].ub = int(b_s[l])
            mdl.addConstr(
                gp.quicksum(z[i, j, l] for j in range(nJ)) + o[i, l] == 1
            )

    # Original availability linking constraint.
    occ = {
        (j, l): gp.quicksum(int(A_s[p, l]) * x[p, j, l]
                            for p in range(P_s_count))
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
    y_index = [(p, k) for p in range(P_s_count)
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
    for p in range(P_s_count):
        ks = [k for (pp, k) in y_index if pp == p]
        if ks:
            mdl.addConstr(gp.quicksum(y[p, k] for k in ks)
                          <= remaining_budget[p])

    travel_expr = gp.quicksum(
        wgt[i, l, j] * z[i, j, l]
        for i in range(nI) for j in range(nJ) for l in W)

    # eq. (11): one safeguard per earlier window that still holds
    # uncommitted intervals. Its committed part is a constant; its
    # remaining intervals all lie in W_h. The tiny absolute slack is the
    # same numerical tolerance milp.optimize_response_then_min_relocations()
    # gives its response cap, so an incumbent that exactly reproduces B_sq
    # is never rejected for round-off when eps = 0.
    for q, W_q, B_q in safeguards:
        reopt = [l for l in W_q if l >= tau]
        if not set(reopt) <= in_window:
            raise RuntimeError(f"safeguard of window {q} reaches beyond W_h")
        fixed = sum(committed_cost[l] for l in W_q if l < tau)
        mdl.addConstr(
            fixed + gp.quicksum(wgt[i, l, j] * z[i, j, l]
                                for i in range(nI) for j in range(nJ)
                                for l in reopt)
            <= (1.0 + safeguard_eps) * B_q + max(1e-6, 1e-9 * abs(B_q)),
            name=f"safeguard_W{q}")

    mdl._travel_expr = travel_expr
    mdl._relocation_expr = y.sum()
    mdl._primary_mip_gap = mip_gap
    mdl._edge_of = edge_of
    mdl.setObjective(travel_expr, GRB.MINIMIZE)

    if start_site:
        for (p, l), c in start_site.items():
            for j in range(nJ):
                x[p, j, l].Start = 1.0 if j == c else 0.0

    return mdl, x, y, z, o, edge_of, wgt


def _solve_zone_window_lexicographic(mdl, x, y, mip_gap, relocation_time_limit,
                                     minimize_relocations=True,
                                     relocation_penalty=0.0,
                                     zone_time_limit=None):
    """milp.optimize_response_then_min_relocations() with a capped phase 2
    and an optional per-relocation penalty -- the same staged solve
    ESTDH_T_Exogeous.py's _solve_window_lexicographic() uses for its
    (non-spatial) rolling-horizon windows, reused here for one zone's
    window, plus the same zone_time_limit escape hatch
    ESTDH-exogeous.py's _solve_zone_staged() uses for its (single,
    full-horizon) zone solve:

      1. minimize response time (+ eps * relocations if relocation_penalty
         > 0) to the MIP gap `mip_gap`, capped at `zone_time_limit` seconds
         (None = no cap). If the cap stops it above the target gap, the
         incumbent is kept and its actual gap is reported
         (mdl._reported_mip_gap, mdl._time_limited) rather than raising;
      2. if minimize_relocations, keep response time no worse than that
         incumbent and minimize the number of relocations exactly
         (MIPGap = 0), for at most `relocation_time_limit` seconds (None =
         no limit, i.e. proven minimum); otherwise skip this phase and
         keep phase 1's placement (still within the budget R_p^h);
      3. fix the chosen placement and recover its pure response objective.

    relocation_penalty = eps > 0 makes phase 1 minimize
        sum lambda gamma delta z + eps * sum y,
    so a move that does not reduce response time is never free. eps is in
    the objective's units (expected call-minutes) per relocation. The
    reported objective is always the pure response time; the reported
    bound and gap refer to phase 1's (possibly penalized) objective.

    Sets the helper's _reported_* attributes, and mdl._relocation_optimal is
    True iff phase 2 proved the minimum. Returns False if phase 1 found no
    solution."""
    travel_expr = mdl._travel_expr
    relocation_expr = mdl._relocation_expr
    original = {name: float(getattr(mdl.Params, name))
                for name in ("MIPGap", "MIPGapAbs", "NoRelHeurWork", "TimeLimit")}
    total_runtime = 0.0
    try:
        # Phase 1: primary response-time solve (optionally with a small
        # per-relocation penalty), capped at zone_time_limit.
        if relocation_penalty > 0:
            mdl.setObjective(travel_expr + relocation_penalty * relocation_expr,
                             GRB.MINIMIZE)
            print(f"[lex ] phase 1/3: minimize response time + "
                  f"{relocation_penalty:g} * relocations (target gap={mip_gap:.2%})")
        else:
            mdl.setObjective(travel_expr, GRB.MINIMIZE)
            print(f"[lex ] phase 1/3: minimize response time (target gap={mip_gap:.2%})")
        mdl.Params.MIPGap = mip_gap
        if zone_time_limit is not None:
            mdl.Params.TimeLimit = zone_time_limit
        mdl.optimize()
        total_runtime += float(mdl.Runtime)
        if mdl.SolCount == 0:
            mdl._reported_runtime = total_runtime
            mdl._reported_status = int(mdl.Status)
            return False
        primary_upper = float(travel_expr.getValue())
        primary_bound = float(mdl.ObjBound)
        primary_status = int(mdl.Status)
        primary_runtime = float(mdl.Runtime)
        time_limited = mdl.Status == GRB.TIME_LIMIT
        if float(mdl.MIPGap) > mip_gap + 1e-8:
            if not time_limited:
                raise RuntimeError(
                    f"primary response solve stopped at gap={mdl.MIPGap:.4%}, "
                    f"above the required {mip_gap:.4%}")
            print(f"[lex ] phase 1 hit the {zone_time_limit:g} s time limit at "
                  f"gap={mdl.MIPGap:.4%} (target {mip_gap:.2%}); keeping the "
                  "incumbent and reporting its gap")
        mdl.Params.TimeLimit = original["TimeLimit"]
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
        mdl._time_limited = time_limited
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


def _selected_site(x, p, l, nJ):
    chosen = [j for j in range(nJ) if x[p, j, l].X > 0.5]
    if len(chosen) != 1:
        raise RuntimeError(
            f"ambulance {p}, interval {l}: expected exactly one selected "
            f"base, found {len(chosen)}")
    return chosen[0]


def _window_mip_start(W, A_s, committed_site, provisional):
    """MIP start for a window h >= 1: the previous window's provisional
    plan on the overlap W_{h-1} \\ D_{h-1}, and 'stay at the last AVAILABLE
    location' on the newly added intervals. By eq. (10) it needs at most
    R_p^h relocations, and it reproduces the previous window's value on
    every active safeguard, so each window starts from a feasible
    incumbent."""
    tau = W[0]
    start = {}
    for p in range(A_s.shape[0]):
        last = committed_site[p, tau - 1]
        for l in range(tau - 1, -1, -1):
            if A_s[p, l] == 1:
                last = committed_site[p, l]
                break
        for l in W:
            site = provisional.get((p, l), last)
            start[p, l] = site
            if A_s[p, l] == 1:
                last = site
    return start


def export_zone_reports_with_deferred(traj, committed_edges, P, nI, nJ, L,
                                      site_ids, zips, delta_ff, gamma,
                                      lam, A, m_p, outdir):
    """Export the zone's COMMITTED trajectories and diagnostics without
    assigning a fake external ambulance to deferred demand.

    traj            : {p: [local site index for every interval 0..L-1]},
                      the plan assembled from the committed D_h of every
                      rolling window.
    committed_edges : one dict per Plan-A edge (p, k, l_from, l_to,
                      y_value, window), each committed -- and so deducted
                      from the budget -- exactly once (eq. 10).

    Deferred demand receives no local response time. It is evaluated only
    after all zonal deployment plans are merged and the original global
    dispatch rule is applied.
    """
    os.makedirs(outdir, exist_ok=True)
    is_avail = lambda p, l: bool(A[p, l])

    # Service trajectory and base trajectory.
    tdf = pd.DataFrame(
        {l: [(int(site_ids[traj[p][l]]) if is_avail(p, l) else "")
             for p in range(P)] for l in range(L)},
        index=[f"amb_{p}" for p in range(P)],
    )
    tdf.index.name = "ambulance"
    tdf.to_csv(os.path.join(outdir, "ambulance_trajectory.csv"))

    bdf = pd.DataFrame(
        {l: [int(site_ids[traj[p][l]]) for p in range(P)]
         for l in range(L)},
        index=[f"amb_{p}" for p in range(P)],
    )
    bdf.index.name = "ambulance"
    bdf.to_csv(os.path.join(outdir, "ambulance_base_trajectory.csv"))

    # Demand report. If no local ambulance is available, do not invent an
    # external ambulance. Mark the demand as deferred.
    rows = []
    local_wtt = 0.0
    deferred_calls = 0.0
    total_calls = float(lam[:, :L].sum())

    for l in range(L):
        at_node = {}
        for p in range(P):
            if is_avail(p, l):
                at_node.setdefault(traj[p][l], []).append(f"amb_{p}")
        active = list(at_node.keys())

        for i in range(nI):
            call_weight = float(lam[i, l])
            if not active:
                deferred_calls += call_weight
                rows.append({
                    "hour": l,
                    "demand_MODZCTA": zips[i],
                    "assigned_node_CLUSTER_ID": "",
                    "ambulances_at_node": "",
                    "freeflow_min": np.nan,
                    "congestion_gamma": round(float(gamma[i, l]), 3),
                    "travel_time_min": np.nan,
                    "deferred": 1,
                })
                continue

            j = min(active, key=lambda jj: delta_ff[i, jj])
            tt = float(gamma[i, l] * delta_ff[i, j])
            local_wtt += call_weight * tt
            rows.append({
                "hour": l,
                "demand_MODZCTA": zips[i],
                "assigned_node_CLUSTER_ID": int(site_ids[j]),
                "ambulances_at_node": ";".join(at_node[j]),
                "freeflow_min": round(float(delta_ff[i, j]), 3),
                "congestion_gamma": round(float(gamma[i, l]), 3),
                "travel_time_min": round(tt, 3),
                "deferred": 0,
            })

    pd.DataFrame(rows).to_csv(
        os.path.join(outdir, "demand_assignments.csv"), index=False
    )

    # Relocation ledger: the original Plan A accounting, one row per
    # committed edge, plus the window whose D_h committed it.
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
        os.path.join(outdir, "relocation_ledger.csv"), index=False
    )

    served_calls = total_calls - deferred_calls
    summary = {
        "local_served_weighted_travel_time": round(local_wtt, 2),
        "expected_total_calls": round(total_calls, 2),
        "served_expected_calls": round(served_calls, 2),
        "deferred_expected_calls": round(deferred_calls, 2),
        "deferred_call_share": (deferred_calls / total_calls if total_calls > 0 else 0.0),
        "local_served_avg_response_time_min": (
            round(local_wtt / served_calls, 3) if served_calls > 0 else np.nan
        ),
    }
    return summary


def solve_zone(s, N_s, J_s, amb_idx, lam, gamma, delta_ff, zips, site_ids, A,
               m_p, L, run_id, mip_gap, reloc_eps, outdir, b_sl,
               windows=None, safeguard_eps=0.0, relocation_time_limit=None,
               minimize_relocations=True, relocation_penalty=0.0,
               zone_time_limit=None):
    """Algorithm 1, lines 5-18, for zone s: roll the restricted zonal SPMP
    over `windows` (make_rolling_windows(); None = the single full-horizon
    window of Version 1), commit D_h of every window, then export the
    assembled COMMITTED plan.

    Each window is solved by _solve_zone_window_lexicographic() with the
    given relocation_time_limit, minimize_relocations, relocation_penalty
    and zone_time_limit (see that function for what each controls).
    zone_time_limit caps every zone-window's phase-1 response-time solve;
    if any window hits it, sol["time_limited"] is True and sol["mip_gap"]
    is that window's actual (possibly loose) gap rather than a proven one.

    Returns (sol, summary, zone_dir, records), where records maps window h
    to its milp.record_run() row."""
    lam_s = lam[N_s][:, :L]
    gamma_s = gamma[N_s][:, :L]
    delta_s = delta_ff[np.ix_(N_s, J_s)]
    A_s = A[amb_idx][:, :L]
    m_s = [m_p[p] for p in amb_idx]
    zips_s = [zips[i] for i in N_s]
    site_ids_s = [site_ids[j] for j in J_s]
    P_s_count = len(amb_idx)
    nI_s, nJ_s = len(zips_s), len(site_ids_s)
    b_s = {l: int(b_sl[s, l]) for l in range(L)}
    windows = windows or make_rolling_windows(L, L, 0)

    # Consistency check: b_sl must describe the fixed local fleet.
    for l in range(L):
        expected = int(int(A_s[:, l].sum()) == 0)
        if b_s[l] != expected:
            raise RuntimeError(
                f"zone {s}, interval {l}: b_sl={b_s[l]} but local "
                f"availability implies {expected}"
            )

    edges = plan_a_edges(A_s, m_s)
    R = {p: m_s[p] for p in range(P_s_count)}     # R_p^1 = m_p     (line 5)
    committed_site = {}   # (p, l) -> local site index, l already committed
    committed_cost = {}   # l -> zonal cost of the committed z-bar at l
    committed_edges = []  # Plan-A edges whose destination l_to is committed
    provisional = {}      # (p, l) -> local site, l in W_{h-1} \ D_{h-1}
    B = {}                # q -> reference objective B_sq       (line 13)
    records, window_rows, stats = {}, [], []

    for win in windows:                                           # line 6
        h, tau, W, D = win["h"], win["tau"], win["W"], win["D"]  # lines 7-9
        in_W, in_D = set(W), set(D)

        # Line 10: the most recent committed location of each ambulance is
        # the predecessor state of every Plan-A edge that enters W_h.
        carry_in = {(p, l_from): committed_site[p, l_from]
                    for p in range(P_s_count)
                    for l_from, l_to in edges[p]
                    if l_to in in_W and l_from < tau}
        # Line 12: the safeguard (11) of every earlier window that still
        # holds uncommitted intervals; R holds the budgets R_p^h of (9).
        active = [(q, windows[q]["W"], B[q]) for q in range(h)
                  if windows[q]["W"][-1] >= tau]
        R_before = dict(R)

        # Lines 11-13: build and solve the restricted SPMP over W_h.
        # NoRelHeurWork = 180 was tuned for the full-horizon model, whose
        # root relaxation is expensive. A window gets the share 180*|D_h|/L,
        # so the windows of a zone together get exactly the NoRel budget of
        # one full-horizon solve (Version 1 keeps 180). Without this, a
        # small window whose gap NoRel alone cannot close burns all 180
        # units although its root relaxation closes the gap at once.
        mdl, x, y, z, o, edge_of, wgt = build_zone_window_spmp(
            lam_s, gamma_s, delta_s, A_s, b_s, W, edges, carry_in, R,
            active, committed_cost, safeguard_eps, mip_gap,
            start_site=(_window_mip_start(W, A_s, committed_site, provisional)
                        if h > 0 else None),
            norel_work=180 * len(D) / L)
        milp.start_gurobi_log(mdl, run_id, method="estdh", zone=s, window=h)
        _solve_zone_window_lexicographic(
            mdl, x, y, mip_gap, relocation_time_limit,
            minimize_relocations, relocation_penalty, zone_time_limit)
        records[h] = milp.record_run(mdl, run_id, method="estdh", zone=s,
                                     window=h)
        if mdl.SolCount == 0:
            mdl.dispose()
            raise RuntimeError(
                f"zone {s}, window {h}: no feasible ESTDH zonal solution")
        # B_sh: objective of this window's final incumbent -- the plan whose
        # look-ahead part the next window starts from.
        B[h] = float(mdl._reported_objective)

        site_at = {(p, l): _selected_site(x, p, l, nJ_s)
                   for p in range(P_s_count) for l in W}
        for (p, k), (l_from, l_to) in edge_of.items():
            src = (committed_site[p, l_from] if l_from < tau
                   else site_at[p, l_from])
            moved = int(src != site_at[p, l_to])
            if abs(float(y[p, k].X) - moved) > 1e-5:
                raise RuntimeError(
                    f"zone {s}, window {h}: relocation mismatch for "
                    f"ambulance {p}, edge {l_from}->{l_to}: "
                    f"physical_move={moved}, y={y[p, k].X:.8f}")

        # Line 14: commit only the decisions of D_h.
        for (p, l), site in site_at.items():
            if l in in_D:
                committed_site[p, l] = site
        for l in D:
            committed_cost[l] = float(sum(
                wgt[i, l, j] * z[i, j, l].X
                for i in range(nI_s) for j in range(nJ_s)))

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
                    f"zone {s}, window {h}: ambulance {p} overspent its "
                    "remaining relocation budget")
        provisional = {key: site for key, site in site_at.items()
                       if key[1] not in in_D}

        stats.append({
            "best_bound": float(mdl._reported_best_bound),
            "mip_gap": float(mdl._reported_mip_gap),
            "runtime_s": float(mdl._reported_runtime),
            "relocation_optimal": bool(mdl._relocation_optimal),
            "primary_runtime_s": float(mdl._primary_runtime),
            "relocation_runtime_s": float(mdl._relocation_runtime),
            "cleanup_runtime_s": float(mdl._cleanup_runtime),
            "time_limited": bool(getattr(mdl, "_time_limited", False)),
        })
        window_rows.append({
            "zone": s,
            "window": h,
            "W_h": f"{W[0]}-{W[-1]}",
            "D_h": f"{D[0]}-{D[-1]}",
            "active_safeguards": ";".join(f"W{q}" for q, _, _ in active),
            "reference_objective_B": round(B[h], 6),
            "committed_cost": round(sum(committed_cost[l] for l in D), 6),
            "committed_relocations": n_moves,
            "remaining_budget_before": ";".join(
                f"amb_{amb_idx[p]}={R_before[p]}" for p in range(P_s_count)),
            "remaining_budget_after": ";".join(
                f"amb_{amb_idx[p]}={R[p]}" for p in range(P_s_count)),
            "status": records[h]["status"],
            "mip_gap": round(stats[-1]["mip_gap"], 6),
            "runtime_s": round(stats[-1]["runtime_s"], 3),
            "time_limited": stats[-1]["time_limited"],
        })
        print(f"[zone {s} window {h}] W={W[0]}-{W[-1]} D={D[0]}-{D[-1]}  "
              f"safeguards={[q for q, _, _ in active]}  B={B[h]:.2f}  "
              f"committed relocations={n_moves}  "
              f"R={[R[p] for p in range(P_s_count)]}")
        mdl.dispose()

    # Every Plan-A edge was committed -- hence deducted from the budget --
    # exactly once, the induction behind Proposition 5.1.
    committed_keys = [(e["p"], e["k"]) for e in committed_edges]
    all_keys = {(p, k) for p in range(P_s_count) for k in range(len(edges[p]))}
    if (len(committed_keys) != len(set(committed_keys))
            or set(committed_keys) != all_keys):
        raise RuntimeError(
            f"zone {s}: committed Plan-A edges do not cover every edge "
            "exactly once")

    traj = {p: [committed_site[p, l] for l in range(L)]
            for p in range(P_s_count)}
    zone_dir = os.path.join(outdir, "estdh_zones", f"zone_{s}")
    summary = export_zone_reports_with_deferred(
        traj, committed_edges, P_s_count, nI_s, nJ_s, L,
        site_ids_s, zips_s, delta_s, gamma_s,
        lam_s, A_s, m_s, zone_dir
    )
    pd.DataFrame(window_rows).to_csv(
        os.path.join(zone_dir, "window_log.csv"), index=False)

    moves_by_p = {p: 0 for p in range(P_s_count)}
    for e in committed_edges:
        moves_by_p[e["p"]] += e["y_value"]
    objective = float(sum(committed_cost[l] for l in range(L)))
    sol = {
        "objective_travel_time": objective,
        "objective_with_penalty": objective,
        # A window bound is conditional on the decisions committed before
        # it, so a rolling-horizon plan has no valid lower bound; only the
        # single full-horizon window of Version 1 keeps its bound.
        "best_bound": stats[0]["best_bound"] if len(windows) == 1 else None,
        "mip_gap": max(st["mip_gap"] for st in stats),
        "runtime_s": sum(st["runtime_s"] for st in stats),
        "total_relocations": sum(moves_by_p.values()),
        "relocation_optimal": all(st["relocation_optimal"] for st in stats),
        "primary_runtime_s": sum(st["primary_runtime_s"] for st in stats),
        "relocation_runtime_s": sum(st["relocation_runtime_s"]
                                    for st in stats),
        "cleanup_runtime_s": sum(st["cleanup_runtime_s"] for st in stats),
        "windows": len(windows),
        "time_limited": any(st["time_limited"] for st in stats),
        "trajectory": {str(p): [(int(site_ids_s[traj[p][l]]) if A_s[p, l]
                                 else None) for l in range(L)]
                       for p in range(P_s_count)},
        "relocations": {str(p): moves_by_p[p] for p in range(P_s_count)},
    }
    return sol, summary, zone_dir, records


# ----------------------------------------------------------------------
# 5. Merge per-zone CSV reports -> top-level estdh_*.csv (global amb ids)
# ----------------------------------------------------------------------
def _remap_amb_label(label, amb_idx):
    """'amb_3' (local zone index 3) -> 'amb_{amb_idx[3]}' (global id)."""
    local = int(label.split("_")[1])
    return f"amb_{amb_idx[local]}"


def _remap_amb_list_str(cell, amb_idx):
    if not isinstance(cell, str) or not cell:
        return cell
    return ";".join(_remap_amb_label(a, amb_idx) for a in cell.split(";"))


def _merge_zone_csv_indexed(zone_dirs_amb, filename):
    """ambulance_trajectory.csv / ambulance_base_trajectory.csv: row index
    is 'amb_{local}' -> renamed to 'amb_{global}', concatenated, and
    sorted by global ambulance id."""
    parts = []
    for zone_dir, amb_idx in zone_dirs_amb:
        df = pd.read_csv(os.path.join(zone_dir, filename), index_col=0)
        df.index = [_remap_amb_label(ix, amb_idx) for ix in df.index]
        parts.append(df)
    merged = pd.concat(parts)
    merged.index.name = "ambulance"
    merged = merged.loc[sorted(merged.index, key=lambda s: int(s.split("_")[1]))]
    return merged


def _merge_zone_csv_flat(zone_dirs_amb, filename, amb_cols):
    """demand_assignments.csv / relocation_ledger.csv: plain row concat,
    with the given columns' 'amb_{local}' references remapped to global."""
    parts = []
    for zone_dir, amb_idx in zone_dirs_amb:
        df = pd.read_csv(os.path.join(zone_dir, filename))
        for col in amb_cols:
            if col not in df.columns:
                continue
            if col == "ambulances_at_node":
                df[col] = df[col].apply(lambda c: _remap_amb_list_str(c, amb_idx))
            else:
                df[col] = df[col].apply(lambda c: _remap_amb_label(c, amb_idx))
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------
# 5b. Global re-evaluation of the MERGED (re)location plan -- removes the
#     same-zone-only restriction from the REPORTED objective
# ----------------------------------------------------------------------
def compute_global_tt_table(traj_df, gamma, delta_ff, site_ids, L):
    """tt[i,l] = gamma[i,l] * delta_ff[i, nearest AVAILABLE site at l],
    under the MERGED ESTDH (re)location plan traj_df -- the same "fix the
    plan, dispatch every demand node to its nearest available ambulance
    across the WHOLE region, no zone restriction" rule
    evaluate_global_dispatch() sums into a single objective. Exposed
    separately so anything that needs the fixed ESTDH deployment's
    per-(i, l) travel time (e.g. a replication-testing Monte Carlo sim,
    mirroring replication testing.py's compute_tt_table() for the
    monolithic MILP) can reuse it without re-deriving the same logic.

    traj_df: MERGED estdh_ambulance_trajectory.csv (global amb ids as the
    index, interval columns "0".."L-1", blank cell = that ambulance is
    unavailable this interval, exactly export_reports()'s own "service
    view" convention -- a blank cell already means "unavailable", so no
    separate availability matrix is needed here)."""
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
                f"at interval {l} -- this should be impossible given "
                "build_spmp()'s own availability check; something is "
                "wrong with the merged trajectory.")
        active_js = list(active_js)
        for i in range(nI):
            best_j = min(active_js, key=lambda j: delta_ff[i, j])
            tt[i, l] = gamma[i, l] * delta_ff[i, best_j]
    return tt


def evaluate_global_dispatch(traj_df, lam, gamma, delta_ff, site_ids, L):
    """The zone-by-zone objective (combined_sol['objective_travel_time'],
    sum over zones) is the objective of each RESTRICTED subproblem --
    each zone can only dispatch to its own (possibly border-expanded)
    J_s^+. That restriction exists purely to make each subproblem small
    enough to solve fast; it should NOT carry into the number reported
    against the monolithic MILP.

    This fixes the ESTDH (re)location plan and re-assigns EVERY demand
    node to its nearest AVAILABLE ambulance location across the WHOLE
    service region (see compute_global_tt_table for the per-(i, l) rule).
    No MILP needed: uncapacitated nearest-site assignment is just an
    argmin per (i, l).

    Returns (global_weighted_travel_time, global_avg_response_min).
    When deferred assignments occur, the zonal model objective excludes
    those deferred calls and is therefore diagnostic only; no ordering
    between the zonal model objective and the global objective is implied.
    """
    tt = compute_global_tt_table(traj_df, gamma, delta_ff, site_ids, L)
    total_wtt = float((lam[:, :L] * tt).sum())
    total_calls = float(lam[:, :L].sum())
    return total_wtt, total_wtt / total_calls


_ESTDH_RUN_LOG_V1_COLUMNS = (
    "timestamp", "run_id", "P", "L", "relocation_budget_total",
    "objective", "avg_response_time_min", "restricted_objective",
    "restricted_avg_response_time_min", "best_bound", "mip_gap",
    "solve_runtime_s", "global_eval_runtime_s", "total_relocations_used",
    "expected_total_calls",
)

_ESTDH_RUN_LOG_V2_COLUMNS = (
    "timestamp", "run_id", "P", "L", "relocation_budget_total",
    "objective", "avg_response_time_min", "zonal_model_objective",
    "deferred_expected_calls", "deferred_call_share", "best_bound",
    "mip_gap", "solve_runtime_s", "global_eval_runtime_s",
    "total_relocations_used", "expected_total_calls",
)

_ESTDH_RUN_LOG_V3_COLUMNS = _ESTDH_RUN_LOG_V2_COLUMNS + (
    "relocation_optimal", "primary_runtime_s", "relocation_runtime_s",
    "cleanup_runtime_s", "zonal_best_bound", "zonal_mip_gap",
    "max_individual_zonal_mip_gap", "relocation_optimal_scope",
)

_ESTDH_RUN_LOG_COLUMNS = _ESTDH_RUN_LOG_V3_COLUMNS + (
    "commit_intervals_o", "lookahead_intervals_v", "safeguard_eps",
    "windows_per_zone",
)

_GLOBAL_EVAL_V1_COLUMNS = (
    "run_id", "restricted_objective", "global_objective",
    "global_avg_response_min", "expected_total_calls", "improvement_pct",
    "global_runtime_s",
)

_GLOBAL_EVAL_COLUMNS = (
    "run_id", "zonal_model_objective", "global_objective",
    "global_avg_response_min", "expected_total_calls",
    "deferred_expected_calls", "deferred_call_share", "global_runtime_s",
)


def _normalize_versioned_csv(out, target_columns, legacy_schemas,
                             aliases=None):
    """Rewrite a mixed-version CSV into one canonical schema.

    Historical ESTDH loggers appended new-format rows below old headers, so
    pandas cannot parse those files. Read with csv.reader, select the schema
    for each row by its exact width, rename known aliases, and atomically
    rewrite every row in target-column order. Unknown widths fail before the
    original file is touched.
    """
    if not os.path.isfile(out) or os.path.getsize(out) == 0:
        return False

    target_columns = tuple(target_columns)
    schemas = [tuple(schema) for schema in legacy_schemas]
    if target_columns not in schemas:
        schemas.append(target_columns)
    aliases = aliases or {}

    by_width = {}
    for schema in schemas:
        prior = by_width.get(len(schema))
        if prior is not None and prior != schema:
            raise RuntimeError(
                f"ambiguous CSV schemas with {len(schema)} columns for {out}")
        by_width[len(schema)] = schema

    with open(out, newline="", encoding="utf-8-sig") as src:
        raw_rows = list(csv.reader(src))
    if not raw_rows:
        return False

    header = tuple(raw_rows[0])
    if header not in schemas:
        raise RuntimeError(
            f"unrecognized CSV header in {out}: {len(header)} columns")

    normalized = []
    needs_rewrite = header != target_columns
    for line_no, values in enumerate(raw_rows[1:], start=2):
        if not values or not any(value != "" for value in values):
            needs_rewrite = True
            continue
        schema = (header if len(values) == len(header)
                  else by_width.get(len(values)))
        if schema is None:
            raise RuntimeError(
                f"unrecognized CSV row width in {out} line {line_no}: "
                f"saw {len(values)} fields")
        needs_rewrite = needs_rewrite or schema != target_columns
        record = dict(zip(schema, values))
        for old_name, new_name in aliases.items():
            if record.get(new_name, "") == "" and record.get(old_name, "") != "":
                record[new_name] = record[old_name]
        normalized.append({column: record.get(column, "")
                           for column in target_columns})

    if not needs_rewrite:
        return False

    backup = out + ".pre-schema-migration.bak"
    if not os.path.exists(backup):
        shutil.copy2(out, backup)

    directory = os.path.dirname(os.path.abspath(out))
    fd, temp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(out)}.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as dst:
            writer = csv.DictWriter(
                dst, fieldnames=target_columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(normalized)
        os.chmod(temp_path, stat.S_IMODE(os.stat(out).st_mode))
        os.replace(temp_path, out)
    except Exception:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        raise
    return True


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


def _round_or_blank(value, ndigits):
    """round() that leaves a not-applicable metric (None) blank in a CSV."""
    return "" if value is None else round(value, ndigits)


def log_estdh_run(run_id, P, L, m_p, combined_sol, combined_summary,
                  global_objective, global_avg_response_min, global_runtime_s,
                  out=None, commit_intervals=None, lookahead_intervals=None,
                  safeguard_eps=None, n_windows=None):
    """Appends one row to estdh_run_log.csv. Unlike logs/summary_results.csv,
    this file is written ONLY by ESTDH (never by test.py's monolithic
    runs, which use their own separate run_log.csv), so it has its own
    schema rather than borrowing test.log_run()'s. The PRIMARY objective/
    avg_response_time_min columns here are the GLOBAL re-evaluation
    numbers (evaluate_global_dispatch) -- the fair ones to compare
    against the monolithic MILP's run_log.csv -- with the restricted
    (sum-over-zones) numbers and both runtimes (solving vs. the global
    re-evaluation itself) kept alongside for reference. The zonal
    bound/gap columns stay blank for a rolling-horizon run (more than one
    window per zone), which has no valid lower bound; the max individual
    zone-window gap is always filled."""
    out = out or os.path.join(OUTDIR, "estdh_run_log.csv")
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "P": P,
        "L": L,
        "relocation_budget_total": sum(m_p),
        "objective": round(global_objective, 3),
        "avg_response_time_min": round(global_avg_response_min, 3),
        "zonal_model_objective": round(combined_sol["objective_travel_time"], 3),
        "deferred_expected_calls": combined_summary["deferred_expected_calls"],
        "deferred_call_share": round(combined_summary["deferred_call_share"], 6),
        # Backward-compatible fields: these are ZONAL metrics and are not a
        # bound/gap on the post-hoc global objective above.  The explicitly
        # named copies below prevent that distinction from being lost.
        "best_bound": _round_or_blank(combined_sol["best_bound"], 3),
        "mip_gap": _round_or_blank(combined_sol["mip_gap"], 5),
        "solve_runtime_s": round(combined_sol["runtime_s"], 2),
        "global_eval_runtime_s": round(global_runtime_s, 4),
        "total_relocations_used": combined_sol["total_relocations"],
        "expected_total_calls": combined_summary["expected_total_calls"],
        "relocation_optimal": combined_sol["relocation_optimal"],
        "primary_runtime_s": round(combined_sol["primary_runtime_s"], 2),
        "relocation_runtime_s": round(combined_sol["relocation_runtime_s"], 2),
        "cleanup_runtime_s": round(combined_sol["cleanup_runtime_s"], 2),
        "zonal_best_bound": _round_or_blank(combined_sol["best_bound"], 3),
        "zonal_mip_gap": _round_or_blank(combined_sol["mip_gap"], 5),
        "max_individual_zonal_mip_gap": round(
            combined_sol["max_zonal_mip_gap"], 5),
        "relocation_optimal_scope": (
            "independent per-zone response caps" if (n_windows or 1) == 1
            else "independent per-zone, per-window response caps"),
        "commit_intervals_o": "" if commit_intervals is None else commit_intervals,
        "lookahead_intervals_v": ("" if lookahead_intervals is None
                                  else lookahead_intervals),
        "safeguard_eps": "" if safeguard_eps is None else safeguard_eps,
        "windows_per_zone": "" if n_windows is None else n_windows,
    }
    _normalize_versioned_csv(
        out, _ESTDH_RUN_LOG_COLUMNS,
        (_ESTDH_RUN_LOG_V1_COLUMNS, _ESTDH_RUN_LOG_V2_COLUMNS,
         _ESTDH_RUN_LOG_V3_COLUMNS),
        aliases={
            "restricted_objective": "zonal_model_objective",
            "best_bound": "zonal_best_bound",
            "mip_gap": "zonal_mip_gap",
        },
    )
    _append_csv_row(out, row, _ESTDH_RUN_LOG_COLUMNS)
    print(f"[out ] run logged -> {out}")
    return row


def log_global_eval(run_id, zonal_model_objective, global_objective,
                    global_avg_response_min, expected_total_calls,
                    global_runtime_s=None, deferred_expected_calls=None,
                    deferred_call_share=None, out=None):
    """Log the final global evaluation.

    The zonal model objective is retained only as a diagnostic because
    deferred demand has zero contribution inside the zonal solves. The
    global objective is the only objective used for comparison with the
    monolithic MILP.
    """
    out = out or os.path.join(OUTDIR, "estdh_global_eval.csv")
    row = {
        "run_id": run_id,
        "zonal_model_objective": round(zonal_model_objective, 3),
        "global_objective": round(global_objective, 3),
        "global_avg_response_min": round(global_avg_response_min, 3),
        "expected_total_calls": round(expected_total_calls, 2),
        "deferred_expected_calls": (round(deferred_expected_calls, 2)
                                    if deferred_expected_calls is not None else ""),
        "deferred_call_share": (round(deferred_call_share, 6)
                                if deferred_call_share is not None else ""),
        "global_runtime_s": round(global_runtime_s, 4) if global_runtime_s is not None else "",
    }
    _normalize_versioned_csv(
        out, _GLOBAL_EVAL_COLUMNS, (_GLOBAL_EVAL_V1_COLUMNS,),
        aliases={"restricted_objective": "zonal_model_objective"},
    )
    _append_csv_row(out, row, _GLOBAL_EVAL_COLUMNS)
    print(f"[out ] global evaluation logged -> {out}")
    return row


# ----------------------------------------------------------------------
# 6. Aggregate logging -- estdh_run_log.csv + one row in summary_results.csv
# ----------------------------------------------------------------------
def _migrate_header_if_needed(out, new_columns):
    """Extend an append-only CSV schema with new trailing columns.

    This helper is only for files such as summary_results.csv whose existing
    columns never move or change meaning. Versioned logs with renamed,
    inserted, or removed fields must use _normalize_versioned_csv instead.
    If `out` is missing any `new_columns`, rewrite it with those columns added
    (blank for existing rows). This only needs to run once per new column;
    after that,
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


def record_estdh_total(run_id, zone_records, zonal_objective, zonal_bound=None,
                       global_objective=None, global_runtime_s=None, out=None):
    """Aggregates every zone-window milp.record_run() row (zone_records:
    {(zone, window): row}) into one 'estdh_total' row, appended to the
    SAME logs/summary_results.csv record_run() writes to. Adds two
    columns AT THE END beyond record_run()'s own fixed 10-column schema
    -- global_objective, global_runtime_s -- so the fair
    (global-reassignment) number sits right next to the per-window and
    monolithic rows in the same file. test.record_run() itself is
    untouched; _migrate_header_if_needed() makes room for the 2 new
    columns the first time this runs against an existing file.

    objective is the committed zonal objective, each interval counted once
    (summing the window objectives would double-count look-ahead
    intervals). best_bound/mip_gap need zonal_bound, which exists only when
    every zone ran as one full-horizon window; otherwise they are blank."""
    out = out or os.path.join(milp.LOGDIR, "summary_results.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if any(r["objective"] is None for r in zone_records.values()):
        raise RuntimeError(
            "record_estdh_total: at least one zone window had no incumbent")
    aggregate_gap = (None if zonal_bound is None else max(
        0.0, (zonal_objective - zonal_bound) /
        max(abs(zonal_objective), 1e-10)))

    all_optimal = all(r["status"] == "OPTIMAL" for r in zone_records.values())
    row = {
        "run_id": run_id,
        "method": "estdh_total",
        "zone": "NA",
        "window": "NA",
        "objective": round(zonal_objective, 6),
        "best_bound": _round_or_blank(zonal_bound, 6),
        "mip_gap": _round_or_blank(aggregate_gap, 6),
        "runtime": round(sum(r["runtime"] for r in zone_records.values()), 3),
        "status": "OPTIMAL" if all_optimal else "MIXED:" + ",".join(
            f"{s}/{h}={r['status']}" for (s, h), r in zone_records.items()),
        "sol_count": min(r["sol_count"] for r in zone_records.values()),
        "global_objective": round(global_objective, 6) if global_objective is not None else "",
        "global_runtime_s": round(global_runtime_s, 4) if global_runtime_s is not None else "",
    }
    _migrate_header_if_needed(out, ["global_objective", "global_runtime_s"])
    df = pd.DataFrame([row])
    df.to_csv(out, mode="a", header=not os.path.isfile(out), index=False)
    print(f"[out ] estdh_total logged -> {out}")
    return row


# ----------------------------------------------------------------------
# 7. Main driver
# ----------------------------------------------------------------------
def run_estdh(P, m_p, availability_csv=None, bases_csv=None, distance_csv=None,
             L=None, mip_gap=0.01, reloc_eps=0.0, run_id=None,
             border_extra_k=10, commit_intervals=4, lookahead_intervals=4,
             safeguard_eps=0.01, relocation_time_limit=None,
             minimize_relocations=True, relocation_penalty=0.0,
             zone_time_limit=None):
    """ESTDH Version 2: spatial decomposition plus the safeguarded
    look-ahead rolling horizon within every zone (Algorithm 1 -- see module
    docstring). availability_csv
    defaults to the exogenous availability_A.csv next to this script. bases_csv/
    distance_csv default to the full 300-site pool; pass a matching
    (bases_csv, distance_csv) DOE pair (see doe_cell_to_files.csv) to run
    against a coarser candidate-site set instead -- see load_csl_and_zone
    / load_delta docstrings for why they must be passed together.
    border_extra_k: each zone's candidate set is expanded with the
    nearest `border_extra_k` EXTERNAL sites (see expanded_csl_set()) so
    boundary demand can still reach a nearby CSL just across the zone
    line; 0 disables this (pure same-zone-only J_s).
    commit_intervals (o), lookahead_intervals (v), safeguard_eps (eps):
    the rolling horizon of paper Sec. 5.2 (see make_rolling_windows());
    commit_intervals >= L runs one full-horizon window per zone, i.e. the
    spatial-only Version 1.
    relocation_time_limit caps each zone-window's exact relocation
    minimization in seconds (see _solve_zone_window_lexicographic(); None =
    exact/no limit). minimize_relocations=False skips that minimization in
    every zone-window; relocation_penalty (eps, call-minutes per
    relocation, default 0) adds eps * relocations to every zone-window's
    phase-1 objective instead.
    zone_time_limit caps every zone-window's phase-1 (response-time) solve
    in seconds (None = no cap, i.e. solve to mip_gap unconditionally); if
    the cap is hit, the incumbent is kept and its actual gap is reported
    instead of raising -- see _solve_zone_window_lexicographic()."""
    run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    availability_csv = availability_csv or os.path.join(SCRIPT_DIR, "availability_A.csv")
    if (bases_csv is None) != (distance_csv is None):
        raise ValueError("bases_csv and distance_csv must be given together "
                         "(or both left as None for the full 300-site pool)")
    if safeguard_eps < 0:
        raise ValueError(f"safeguard_eps must be >= 0, got {safeguard_eps!r}")

    zips, dlon, dlat, lam = milp.load_lambda()
    L = L or lam.shape[1]
    gamma = milp.load_gamma(zips=zips, L=L)
    site_ids, slon, slat, site_zone = load_csl_and_zone(bases_csv)
    delta_ff = load_delta(zips, site_ids, distance_csv)
    A = milp.load_availability(availability_csv, P=P, L=L)
    demand_zone = load_demand_zone_map()

    # Spatial candidate sets: start with each zone's own CSLs and then form
    # J_s^+ by adding the requested number of nearby external CSLs.
    N_s, J_s = zone_index_sets(zips, site_ids, site_zone, demand_zone)
    if border_extra_k > 0:
        all_j = list(range(len(site_ids)))
        J_s_before = {s: len(idx) for s, idx in J_s.items()}
        J_s = {s: expanded_csl_set(N_s[s], J_s[s], all_j, delta_ff, border_extra_k)
              for s in J_s}
        for s in sorted(J_s):
            print(f"[border] zone {s}: {J_s_before[s]} own sites + "
                  f"{len(J_s[s]) - J_s_before[s]} nearby external -> "
                  f"{len(J_s[s])} candidate sites")
    # Equity step 1: determine the number P_s of ambulances allocated to
    # each zone from its share of total expected demand.
    demand_share = zone_demand_share(lam, N_s, L)
    P_s = allocate_facilities_equity(P, demand_share)

    # Equity step 2: select the specific ambulance IDs assigned to each
    # zone, using the unchanged exogenous A matrix to minimize
    # demand-weighted zone-periods with no locally available ambulance.
    amb_by_zone, b_sl = assign_ambulances_to_zones(P_s, A, L, lam, N_s)

    # Temporal decomposition: the same rolling windows in every zone
    # (Algorithm 1, line 3).
    windows = make_rolling_windows(L, commit_intervals, lookahead_intervals)
    print(f"[rolling] o={commit_intervals} committed + v={lookahead_intervals} "
          f"look-ahead intervals, eps={safeguard_eps}: H={len(windows)} "
          f"window(s) per zone over L={L} intervals")

    zone_sols, zone_summaries, zone_records = {}, {}, {}
    zone_dirs_amb = []
    for s in sorted(P_s):
        sol, summary, zone_dir, records = solve_zone(
            s, N_s[s], J_s[s], amb_by_zone[s], lam, gamma, delta_ff, zips,
            site_ids, A, m_p, L, run_id, mip_gap, reloc_eps, OUTDIR, b_sl,
            windows=windows, safeguard_eps=safeguard_eps,
            relocation_time_limit=relocation_time_limit,
            minimize_relocations=minimize_relocations,
            relocation_penalty=relocation_penalty,
            zone_time_limit=zone_time_limit)
        zone_sols[s] = sol
        zone_summaries[s] = summary
        for h, record in records.items():
            zone_records[s, h] = record
        zone_dirs_amb.append((zone_dir, amb_by_zone[s]))
        bound_txt = ("n/a" if sol["best_bound"] is None
                     else f"{sol['best_bound']:.2f}")
        print(f"[zone {s}] obj={sol['objective_travel_time']:.2f}  "
              f"bound={bound_txt}  max window gap={sol['mip_gap']:.2%}  "
              f"windows={sol['windows']}  runtime={sol['runtime_s']:.1f}s  "
              f"relocations={sol['total_relocations']}")

    # --- merge per-zone CSV reports into top-level estdh_*.csv -----------
    traj_merged = _merge_zone_csv_indexed(zone_dirs_amb, "ambulance_trajectory.csv")
    traj_merged.to_csv(os.path.join(OUTDIR, "estdh_ambulance_trajectory.csv"))
    base_merged = _merge_zone_csv_indexed(zone_dirs_amb, "ambulance_base_trajectory.csv")
    base_merged.to_csv(os.path.join(OUTDIR, "estdh_ambulance_base_trajectory.csv"))

    dem = _merge_zone_csv_flat(zone_dirs_amb, "demand_assignments.csv",
                               ["ambulances_at_node"])
    dem.to_csv(os.path.join(OUTDIR, "estdh_demand_assignments.csv"), index=False)

    ledger = _merge_zone_csv_flat(zone_dirs_amb, "relocation_ledger.csv",
                                  ["ambulance"])
    ledger.to_csv(os.path.join(OUTDIR, "estdh_relocation_ledger.csv"), index=False)

    window_log = _merge_zone_csv_flat(zone_dirs_amb, "window_log.csv", [])
    window_log.to_csv(os.path.join(OUTDIR, "estdh_window_log.csv"), index=False)

    # --- combined scalars --------------------------------------------------
    zonal_objective = sum(s["objective_travel_time"] for s in zone_sols.values())
    if any(s["best_bound"] is None for s in zone_sols.values()):
        # Rolling horizon: no valid lower bound for the committed plan.
        zonal_bound = zonal_gap = None
    else:
        zonal_bound = sum(s["best_bound"] for s in zone_sols.values())
        zonal_gap = max(0.0, (zonal_objective - zonal_bound) /
                        max(abs(zonal_objective), 1e-10))
    combined_sol = {
        "objective_travel_time": zonal_objective,
        "objective_with_penalty": sum(s["objective_with_penalty"] for s in zone_sols.values()),
        "best_bound": zonal_bound,
        "mip_gap": zonal_gap,
        "max_zonal_mip_gap": max(s["mip_gap"] for s in zone_sols.values()),
        "runtime_s": sum(s["runtime_s"] for s in zone_sols.values()),
        "total_relocations": sum(s["total_relocations"] for s in zone_sols.values()),
        "relocation_optimal": all(s["relocation_optimal"]
                                  for s in zone_sols.values()),
        "primary_runtime_s": sum(s["primary_runtime_s"]
                                 for s in zone_sols.values()),
        "relocation_runtime_s": sum(s["relocation_runtime_s"]
                                    for s in zone_sols.values()),
        "cleanup_runtime_s": sum(s["cleanup_runtime_s"]
                                 for s in zone_sols.values()),
        "windows_per_zone": len(windows),
        "zones_time_limited": sum(s["time_limited"] for s in zone_sols.values()),
    }
    ledger_move_count = int((ledger["event"] == "relocate").sum())
    if ledger_move_count != combined_sol["total_relocations"]:
        raise RuntimeError(
            f"merged ledger has {ledger_move_count} physical moves but "
            f"the exact model count is {combined_sol['total_relocations']}")
    total_calls = sum(sm["expected_total_calls"] for sm in zone_summaries.values())
    deferred_calls = sum(sm["deferred_expected_calls"] for sm in zone_summaries.values())
    local_served_wtt = sum(sm["local_served_weighted_travel_time"]
                           for sm in zone_summaries.values())
    combined_summary = {
        "expected_total_calls": round(total_calls, 2),
        "deferred_expected_calls": round(deferred_calls, 2),
        "deferred_call_share": (deferred_calls / total_calls if total_calls > 0 else 0.0),
        "local_served_weighted_travel_time": round(local_served_wtt, 2),
    }

    # --- global re-evaluation: fix the merged (re)location plan, drop the
    # same-zone-only restriction, re-dispatch every demand node to its
    # nearest AVAILABLE ambulance across the whole region (see
    # evaluate_global_dispatch docstring for why this is the fair number
    # to compare against the monolithic MILP) ---------------------------
    t0 = time.perf_counter()
    global_wtt, global_avg = evaluate_global_dispatch(
        traj_merged, lam, gamma, delta_ff, site_ids, L)
    global_runtime_s = time.perf_counter() - t0
    print(f"[global] re-evaluated under the ORIGINAL global assignment rule "
          f"(no zone restriction): objective={global_wtt:.2f}  "
          f"avg_response={global_avg:.3f} min  runtime={global_runtime_s:.3f}s  "
          f"(zonal model objective excluding deferred demand was {combined_sol['objective_travel_time']:.2f})")

    log_estdh_run(run_id, P, L, m_p, combined_sol, combined_summary,
                 global_wtt, global_avg, global_runtime_s,
                 out=os.path.join(OUTDIR, "estdh_run_log.csv"),
                 commit_intervals=commit_intervals,
                 lookahead_intervals=lookahead_intervals,
                 safeguard_eps=safeguard_eps, n_windows=len(windows))
    log_global_eval(
        run_id, combined_sol["objective_travel_time"], global_wtt,
        global_avg, combined_summary["expected_total_calls"],
        global_runtime_s=global_runtime_s,
        deferred_expected_calls=combined_summary["deferred_expected_calls"],
        deferred_call_share=combined_summary["deferred_call_share"]
    )
    record_estdh_total(run_id, zone_records,
                      combined_sol["objective_travel_time"],
                      zonal_bound=combined_sol["best_bound"],
                      global_objective=global_wtt,
                      global_runtime_s=global_runtime_s)

    return {
        "run_id": run_id,
        "P_s": P_s,
        "amb_by_zone": amb_by_zone,
        "b_sl": b_sl,
        "windows": windows,
        "commit_intervals": commit_intervals,
        "lookahead_intervals": lookahead_intervals,
        "safeguard_eps": safeguard_eps,
        "zone_sols": zone_sols,
        "combined_sol": combined_sol,
        "combined_summary": combined_summary,
        "global_runtime_s": global_runtime_s,
        "global_objective": global_wtt,
        "global_avg_response_min": global_avg,
        # exposed so callers (e.g. a replication-testing script) can fix
        # THIS exact ESTDH deployment and re-derive its own per-(i, l)
        # travel-time table via compute_global_tt_table() without
        # re-solving or re-loading data:
        "traj_merged": traj_merged,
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

    P = 15
    m_p = [12] * P                                     # relocation budgets

    # Example using the matching nJ=50 bases/distance pair. Both None would
    # fall back to the full 300-site pool instead.
    BASES_CSV = "Manhattan Ambulance Bases_nJ300.csv"
    DISTANCE_CSV = "Manhattan_ambulance_to_demand_theoreticaldistance_nJ300.csv"

    BORDER_EXTRA_K = 10  # nearest external sites borrowed per zone; 0 = disable

    # Safeguarded look-ahead rolling horizon (paper Sec. 5.2, Algorithm 1).
    # With 30-minute intervals, o = 4 commits 2 h per iteration and v = 4
    # looks 2 h further ahead. COMMIT_INTERVALS >= L (48) = one
    # full-horizon window per zone, i.e. the spatial-only Version 1.
    COMMIT_INTERVALS = 4       # o
    LOOKAHEAD_INTERVALS = 4    # v
    SAFEGUARD_EPS = 0.01       # epsilon of the safeguard constraints (11)
    # Stop rule: per-zone-window cap, in seconds, on the exact relocation
    # minimization; None = prove the minimum in every zone-window.
    RELOCATION_TIME_LIMIT = None
    # False = skip the exact relocation minimization in every zone-window;
    # each one keeps the phase-1 response-time solution, still within the
    # budget m_p.
    MINIMIZE_RELOCATIONS = True
    # Per-relocation penalty eps in phase 1, in expected call-minutes:
    # minimize response time + eps * relocations. A move is then made only
    # if it saves more than eps; 0 = pure response time (moves are free).
    RELOCATION_PENALTY = 0.0
    # Stop rule: per-zone-window cap, in seconds, on the phase-1
    # response-time solve; None = solve to mip_gap unconditionally. If hit,
    # the incumbent is kept and its actual gap is reported instead of
    # raising (sol["time_limited"], combined_sol["zones_time_limited"]).
    ZONE_TIME_LIMIT = None

    result = run_estdh(P, m_p,
                      availability_csv=os.path.join(SCRIPT_DIR, "availability_A.csv"),
                      bases_csv=BASES_CSV, distance_csv=DISTANCE_CSV,
                      border_extra_k=BORDER_EXTRA_K,
                      commit_intervals=COMMIT_INTERVALS,
                      lookahead_intervals=LOOKAHEAD_INTERVALS,
                      safeguard_eps=SAFEGUARD_EPS,
                      relocation_time_limit=RELOCATION_TIME_LIMIT,
                      minimize_relocations=MINIMIZE_RELOCATIONS,
                      relocation_penalty=RELOCATION_PENALTY,
                      zone_time_limit=ZONE_TIME_LIMIT)

    print()
    print("=== ESTDH (spatial-temporal decomposition, Version 2) summary ===")
    print("run_id:", result["run_id"])
    print("P_s per zone:", result["P_s"])
    print("rolling windows per zone:", result["combined_sol"]["windows_per_zone"],
          f"(o={COMMIT_INTERVALS}, v={LOOKAHEAD_INTERVALS}, eps={SAFEGUARD_EPS})")
    print("zonal model objective (diagnostic only):", result["combined_sol"]["objective_travel_time"])
    print("GLOBAL objective (use this vs. monolithic MILP):", result["global_objective"])
    print("GLOBAL avg response time (min):", result["global_avg_response_min"])
    print("GLOBAL evaluation runtime (s):", result["global_runtime_s"])
    if result["combined_sol"]["best_bound"] is None:
        print("best bound / aggregate zonal mip gap: n/a "
              "(a rolling-horizon plan has no valid lower bound)")
    else:
        print("best bound (sum over zones):", result["combined_sol"]["best_bound"])
        print("aggregate zonal mip gap:", f"{result['combined_sol']['mip_gap']:.2%}")
    print("maximum individual zone-window mip gap:",
          f"{result['combined_sol']['max_zonal_mip_gap']:.2%}")
    print("total solve runtime (s, sum over zone windows):", result["combined_sol"]["runtime_s"])
    print("deferred expected calls:", result["combined_summary"]["deferred_expected_calls"])
    print("deferred call share:",
          f"{result['combined_summary']['deferred_call_share']:.2%}")
    print("total relocations:", result["combined_sol"]["total_relocations"])
