# LP relaxation of the SPMP (full availability, eps = 0.1) with the original
# relocation constraints (linear_y1/y2) and with the tighter constraints
# (tight_u, tight_y), for Runs 16, 22, 26 of the factorial design.
import importlib.util, os, sys, time
import numpy as np, pandas as pd
import gurobipy as gp
from gurobipy import GRB

WT = os.path.dirname(os.path.abspath(__file__))
os.chdir(WT); sys.path.insert(0, WT)
spec = importlib.util.spec_from_file_location("estdh_t", os.path.join(WT, "ESTDH_T_Exogeous.py"))
estdh_t = importlib.util.module_from_spec(spec); spec.loader.exec_module(estdh_t)
milp = estdh_t.milp
zips, _, _, lam = milp.load_lambda(); L = lam.shape[1]
gamma = milp.load_gamma(zips=zips, L=L)
EPS = 0.1
RUNS = [(16, 10, 200, 3), (22, 15, 150, 3), (26, 15, 300, 6)]   # run, P, |J|, m_p

def solve(P, delta, m, tight):
    nI, nJ = delta.shape
    w = lam[:, :L, None] * gamma[:, :L, None] * delta[:, None, :]
    md = gp.Model(); md.Params.OutputFlag = 0; md.Params.Threads = 8
    md.Params.Method = 2; md.Params.Crossover = 0
    x = md.addVars(P, nJ, L, lb=0, ub=1); z = md.addVars(nI, nJ, L, lb=0, ub=1)
    y = md.addVars(P, L - 1, lb=0, ub=1)
    md.addConstrs(x.sum(p, "*", l) == 1 for p in range(P) for l in range(L))
    md.addConstrs(z.sum(i, "*", l) == 1 for i in range(nI) for l in range(L))
    md.addConstrs(z[i, j, l] <= x.sum("*", j, l) for i in range(nI) for j in range(nJ) for l in range(L))
    if tight:
        u = md.addVars(P, nJ, L - 1, lb=0)
        md.addConstrs(u[p, j, l] >= x[p, j, l] - x[p, j, l + 1] for p in range(P) for j in range(nJ) for l in range(L - 1))
        md.addConstrs(y[p, l] >= u.sum(p, "*", l) for p in range(P) for l in range(L - 1))
    else:
        md.addConstrs(x[p, j, l] - x[p, j, l + 1] <= y[p, l] for p in range(P) for j in range(nJ) for l in range(L - 1))
        md.addConstrs(x[p, j, l + 1] - x[p, j, l] <= y[p, l] for p in range(P) for j in range(nJ) for l in range(L - 1))
    md.addConstrs(y[p, l] <= 2 - x[p, j, l] - x[p, j, l + 1] for p in range(P) for j in range(nJ) for l in range(L - 1))
    md.addConstrs(y.sum(p, "*") <= m for p in range(P))
    md.setObjective(gp.quicksum(w[i, l, j] * z[i, j, l] for i in range(nI) for j in range(nJ) for l in range(L))
                    + EPS * y.sum(), GRB.MINIMIZE)
    t0 = time.time(); md.optimize()
    return md.ObjVal, time.time() - t0, md.NumConstrs

rows = []
for run, P, J, m in RUNS:
    site_ids, _, _ = estdh_t.load_sites(f"Manhattan Ambulance Bases_nJ{J}.csv")
    delta = estdh_t.load_delta(zips, site_ids, f"Manhattan_ambulance_to_demand_theoreticaldistance_nJ{J}.csv")
    for tight in (False, True):
        v, t, nc = solve(P, delta, m, tight)
        rows.append(dict(run=run, P=P, J=J, m_p=m, formulation="tight" if tight else "original",
                         lp=v, seconds=round(t, 1), constraints=nc))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
