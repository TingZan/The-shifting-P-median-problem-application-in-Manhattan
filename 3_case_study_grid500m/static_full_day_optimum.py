# -*- coding: utf-8 -*-
"""
Full-day optimal STATIC deployment (m_p = 0) -- the reference layout for
comparing the three decompositions at m_p = 0.

With m_p = 0 an ambulance cannot move between two consecutive AVAILABLE
intervals, so it holds one site in every interval in which it is available,
and its site while unavailable does not affect the objective (A_pl = 0 there).
The full-horizon monolithic SPMP with m_p = 0 is therefore EXACTLY this
compact model, with one location variable per ambulance:

    min  sum_l sum_i sum_j lambda_il gamma_il delta_ij z_ijl
    s.t. sum_j x_pj = 1                      for all p
         sum_j z_ijl = 1                     for all i, l
         u_jl = sum_p A_pl x_pj              for all j, l   (available units at j)
         z_ijl <= u_jl                       for all i, j, l
         x_pj in {0, 1},  0 <= z_ijl <= 1

(u_jl is an auxiliary continuous variable; it keeps the linking rows short.)
No temporal window and no zones: the solve sees the whole day and the whole
region, and its bound is a valid lower bound for the m_p = 0 problem.

Data, candidate sites, availability and Gurobi settings are those of the
penalty sweeps (P = 90, availability_A_plus60.csv, nJ = 300 sites); the
loaders and milp.configure_reproducible_params() are reused unchanged. The
ESTDH-T m_p = 0 layout (folder 30) is passed as a MIP start. The resulting
layout is re-evaluated with the same region-wide nearest-available dispatch
as every other method (ESTDH_T_Exogeous.compute_global_tt_table()).

Outputs in OUTPUT_FOLDER:
  static_layout.csv          one row per ambulance: site, coordinates
  static_site_counts.csv     ambulances per occupied site
  static_trajectory.csv      service view (same format as the sweeps'
                             estdh_ambulance_trajectory.csv)
  static_summary.csv         objective, avg response, bound, gap, runtime,
                             and the m_p = 0 results of ESTDH-T/-S/-TS with
                             their distance to this bound
  logs/static_full_day.log   Gurobi log

Run:  ~/anaconda3_x86/bin/python static_full_day_optimum.py
"""

import importlib.util
import os
import time
from datetime import datetime

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================ CONFIG ==================================
P = 90
AVAILABILITY_CSV = "availability_A_plus60.csv"
BASES_CSV = "Manhattan Ambulance Bases_nJ300.csv"
DISTANCE_CSV = "Manhattan_ambulance_to_demand_theoreticaldistance_nJ300.csv"
MIP_GAP = 0.001            # tighter than the sweeps' 1%: this is the reference
TIME_LIMIT = 3600          # s; the gap actually reached is reported
OUTPUT_FOLDER = "34 Static optimum m(p)=0 p=90 qp=300"
WARM_START = os.path.join(
    "30 ESTDH_T penalty sweep p=90 qp=300 o=4 v=4 This is the data for the "
    "case study pure temporal decomposition", "m(p)=0 penalty=0",
    "estdh_ambulance_trajectory.csv")
SWEEP_M0 = {   # m_p = 0 runs of the three decompositions, for the summary
    "ESTDH-T": "30 ESTDH_T penalty sweep p=90 qp=300 o=4 v=4 This is the data "
               "for the case study pure temporal decomposition",
    "ESTDH-S": "31 ESTDH penalty sweep p=90 qp=300 border=10",
    "ESTDH-TS": "33 ESTDH_TS penalty sweep p=90 qp=300 o=4 v=4 border=10 Mac",
}
# Optional (defaults keep earlier runs unchanged):
#   WARM_STARTS: several m_p = 0 trajectory files; the static layout with the
#     lowest response objective among them is the MIP start (else WARM_START);
#   NOREL_WORK: NoRelHeurWork of the static model (default 180).
WARM_STARTS = None
NOREL_WORK = 180
#   ROOT_METHOD: Gurobi Method for the root LP (None = default concurrent;
#     2 = barrier only, which needs one copy of the model, not several).
ROOT_METHOD = None
# ======================================================================

OUTDIR = os.path.join(SCRIPT_DIR, OUTPUT_FOLDER)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    os.makedirs(os.path.join(OUTDIR, "logs"), exist_ok=True)
    # ESTDH_T_Exogeous loads the monolithic helpers as .milp and provides the
    # site / distance loaders and the global dispatch evaluation.
    estdh_t = _load(os.path.join(SCRIPT_DIR, "ESTDH_T_Exogeous.py"), "estdh_t")
    milp = estdh_t.milp

    zips, dlon, dlat, lam = milp.load_lambda()
    L = lam.shape[1]
    gamma = milp.load_gamma(zips=zips, L=L)
    site_ids, slon, slat = estdh_t.load_sites(BASES_CSV)
    delta = estdh_t.load_delta(zips, site_ids, DISTANCE_CSV)
    A = milp.load_availability(os.path.join(SCRIPT_DIR, AVAILABILITY_CSV),
                               P=P, L=L)[:, :L]
    lam, gamma = lam[:, :L], gamma[:, :L]
    nI, nJ = delta.shape
    w = lam[:, :, None] * gamma[:, :, None] * delta[:, None, :]   # (I, L, J)
    total_calls = float(lam.sum())

    mdl = gp.Model("static_full_day")
    mdl.Params.LogFile = os.path.join(OUTDIR, "logs", "static_full_day.log")
    milp.configure_reproducible_params(mdl, mip_gap=MIP_GAP)
    mdl.Params.NoRelHeurWork = NOREL_WORK   # 180 as milp.build_spmp()
    mdl.Params.TimeLimit = TIME_LIMIT
    if ROOT_METHOD is not None:
        mdl.Params.Method = ROOT_METHOD

    x = mdl.addVars(P, nJ, vtype=GRB.BINARY, name="x")
    u = mdl.addVars(nJ, L, lb=0.0, name="u")
    z = mdl.addVars(nI, nJ, L, lb=0.0, ub=1.0, name="z")
    mdl.addConstrs((x.sum(p, "*") == 1 for p in range(P)), name="one_site")
    mdl.addConstrs((z.sum(i, "*", l) == 1 for i in range(nI) for l in range(L)),
                   name="assign")
    mdl.addConstrs((u[j, l] == gp.quicksum(x[p, j] for p in range(P)
                                           if A[p, l] == 1)
                    for j in range(nJ) for l in range(L)), name="avail_units")
    mdl.addConstrs((z[i, j, l] <= u[j, l] for i in range(nI)
                    for j in range(nJ) for l in range(L)), name="link")
    mdl.setObjective(gp.quicksum(w[i, l, j] * z[i, j, l] for i in range(nI)
                                 for j in range(nJ) for l in range(L)),
                     GRB.MINIMIZE)

    # MIP start: the ESTDH-T m_p = 0 layout (one site per ambulance while
    # available; verified constant in that run).
    j_of = {int(cid): j for j, cid in enumerate(site_ids)}

    def static_layout(path):
        """Site index per ambulance of an m_p = 0 trajectory (rows amb_p)."""
        start = pd.read_csv(path, index_col=0)
        layout = []
        for p in range(P):
            sites = {int(float(c)) for c in start.loc[f"amb_{p}"].dropna()}
            if len(sites) != 1:
                raise RuntimeError(f"warm start {path}: ambulance {p} uses {sites}")
            layout.append(j_of[sites.pop()])
        return layout

    def layout_objective(layout):
        traj = pd.DataFrame(
            {str(l): [(int(site_ids[layout[p]]) if A[p, l] == 1 else "")
                      for p in range(P)] for l in range(L)},
            index=[f"amb_{p}" for p in range(P)])
        tt = estdh_t.compute_global_tt_table(traj, gamma, delta, site_ids, L)
        return float((lam * tt).sum())

    candidates = [os.path.join(SCRIPT_DIR, f) for f in (WARM_STARTS or [WARM_START])]
    best = None
    for path in candidates:
        if not os.path.isfile(path):
            print(f"[static] warm start candidate not found: {path}")
            continue
        layout = static_layout(path)
        obj = layout_objective(layout)
        print(f"[static] warm start candidate {obj:.4f}: {path}")
        if best is None or obj < best[0]:
            best = (obj, layout, path)
    warm = best is not None
    if warm:
        print(f"[static] MIP start {best[0]:.4f} from {best[2]}")
        for p, js in enumerate(best[1]):
            for j in range(nJ):
                x[p, j].Start = 1.0 if j == js else 0.0
    else:
        print(f"[static] no MIP start ({WARM_START} not found)")

    print(f"[static] {P} ambulances, {nJ} sites, {nI} nodes, {L} intervals; "
          f"MIPGap={MIP_GAP:.2%}, TimeLimit={TIME_LIMIT}s")
    t0 = time.perf_counter()
    mdl.optimize()
    wall = time.perf_counter() - t0
    if mdl.SolCount == 0:
        raise RuntimeError(f"no solution (status {mdl.Status})")

    site_of = [next(j for j in range(nJ) if x[p, j].X > 0.5) for p in range(P)]

    # Re-evaluate with the region-wide nearest-available dispatch used for
    # every method, via the sweeps' own evaluation routine.
    traj = pd.DataFrame(
        {str(l): [(int(site_ids[site_of[p]]) if A[p, l] == 1 else "")
                  for p in range(P)] for l in range(L)},
        index=[f"amb_{p}" for p in range(P)])
    traj.index.name = "ambulance"
    traj.to_csv(os.path.join(OUTDIR, "static_trajectory.csv"))
    tt = estdh_t.compute_global_tt_table(traj, gamma, delta, site_ids, L)
    objective = float((lam * tt).sum())
    if abs(objective - mdl.ObjVal) > 1e-4 * max(1.0, abs(objective)):
        raise RuntimeError(f"dispatch evaluation {objective:.4f} != model "
                           f"objective {mdl.ObjVal:.4f}")

    layout = pd.DataFrame({
        "ambulance": [f"amb_{p}" for p in range(P)],
        "site_CLUSTER_ID": [int(site_ids[j]) for j in site_of],
        "lon": [float(slon[j]) for j in site_of],
        "lat": [float(slat[j]) for j in site_of],
        "available_intervals": A.sum(axis=1),
    })
    layout.to_csv(os.path.join(OUTDIR, "static_layout.csv"), index=False)
    counts = (layout.groupby(["site_CLUSTER_ID", "lon", "lat"]).size()
              .rename("ambulances").reset_index()
              .sort_values("ambulances", ascending=False))
    counts.to_csv(os.path.join(OUTDIR, "static_site_counts.csv"), index=False)

    bound = float(mdl.ObjBound)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "P": P, "m_p": 0, "sites": nJ,
        "objective": round(objective, 3),
        "avg_response_time_min": round(objective / total_calls, 4),
        "best_bound": round(bound, 3),
        "bound_avg_response_min": round(bound / total_calls, 4),
        "mip_gap": round(float(mdl.MIPGap), 6),
        "status": {GRB.OPTIMAL: "OPTIMAL", GRB.TIME_LIMIT: "TIME_LIMIT"}.get(
            mdl.Status, str(mdl.Status)),
        "runtime_s": round(float(mdl.Runtime), 1),
        "wall_time_s": round(wall, 1),
        "occupied_sites": int(len(counts)),
    }
    # m_p = 0 results of the three decompositions vs this optimum and bound
    for method, folder in SWEEP_M0.items():
        f = os.path.join(SCRIPT_DIR, folder, "sweep_summary.csv")
        if os.path.isfile(f):
            d = pd.read_csv(f)
            r0 = float(d.loc[d["m_p"] == 0, "objective"].iloc[0])
            row[f"{method}_m0_avg_response_min"] = round(r0 / total_calls, 4)
            row[f"{method}_m0_excess_over_bound_pct"] = round(
                100 * (r0 - bound) / bound, 2)
    pd.DataFrame([row]).to_csv(os.path.join(OUTDIR, "static_summary.csv"),
                               index=False)
    print(f"[static] avg response {row['avg_response_time_min']} min, "
          f"bound {row['bound_avg_response_min']} min, gap "
          f"{row['mip_gap']:.3%}, {row['occupied_sites']} sites, "
          f"runtime {row['runtime_s']} s ({row['status']})")
    for k, v in row.items():
        if k.startswith("ESTDH"):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
