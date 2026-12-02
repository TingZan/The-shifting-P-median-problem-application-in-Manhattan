# Lower bound Z_FDPM for every relocation budget: sum over intervals of the
# p-median with k_l = sum_p A_pl medians (Section 4.1 of the paper).
# Same data loaders as static_ils.py.  Usage: python dynamic_lb.py out.csv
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
site_ids, _, _ = estdh_t.load_sites("Manhattan Ambulance Bases_nJ300.csv")
delta = estdh_t.load_delta(zips, site_ids, "Manhattan_ambulance_to_demand_theoreticaldistance_nJ300.csv")
lam, gamma = lam[:, :L], gamma[:, :L]
W = lam * gamma
nI, nJ = delta.shape
calls = lam.sum()
print("nodes", nI, "sites", nJ, "L", L, "calls/day", round(calls, 2), flush=True)

env = gp.Env(empty=True); env.setParam("OutputFlag", 0); env.setParam("Threads", 8); env.start()
cache = {}
def pmedian(l, k):
    key = (l, k)
    if key in cache: return cache[key]
    k = min(k, nJ)
    m = gp.Model(env=env)
    x = m.addVars(nJ, vtype=GRB.BINARY)
    z = m.addVars(nI, nJ, lb=0.0)
    m.setObjective(gp.quicksum(W[i, l] * delta[i, j] * z[i, j] for i in range(nI) for j in range(nJ)), GRB.MINIMIZE)
    m.addConstrs(z.sum(i, "*") == 1 for i in range(nI))
    m.addConstrs(z[i, j] <= x[j] for i in range(nI) for j in range(nJ))
    m.addConstr(x.sum() == k)
    m.Params.MIPGap = 1e-6
    m.optimize()
    cache[key] = (m.ObjVal, m.ObjBound, m.Status)
    return cache[key]

rows = []
for setting, f in [("exogenous", "availability_A2_plus60.csv"), ("full", "availability_all_ones_90.csv")]:
    for P in (30, 60, 90):
        A = milp.load_availability(os.path.join(WT, f), P=P, L=L)[:, :L].astype(int)
        k = A.sum(0)
        t0 = time.time(); obj = bnd = 0.0; nonopt = 0
        for l in range(L):
            o, b, s = pmedian(l, int(k[l]))
            obj += o; bnd += b; nonopt += s != GRB.OPTIMAL
        rows.append(dict(P=P, setting=setting, k_min=int(k.min()), k_max=int(k.max()),
                         Z_FDPM=obj, Z_FDPM_bound=bnd, rt_FDPM=obj / calls, rt_bound=bnd / calls,
                         nonoptimal=nonopt, seconds=round(time.time() - t0, 1)))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
