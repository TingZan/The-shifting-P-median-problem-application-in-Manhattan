# Layout-dependent bound of Proposition demand-variation:
#   Z*(0) - Z*_FDPM <= 1/2 * sum_l e_l * (D(X0) + D(Xl)),
#   e_l = sum_i |w_il - theta_l * lt_i|, D(X) = max_i min_{j in X} delta_ij,
# X0 = optimal static layout (full availability), Xl = optimal p-median of l.
import importlib.util, os, sys
import numpy as np, pandas as pd
import gurobipy as gp
from gurobipy import GRB

WT = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(WT, "41 Case study grid500m qp=300")
os.chdir(WT); sys.path.insert(0, WT)
spec = importlib.util.spec_from_file_location("estdh_t", os.path.join(WT, "ESTDH_T_Exogeous.py"))
e = importlib.util.module_from_spec(spec); spec.loader.exec_module(e)
m = e.milp
zips, _, _, lam = m.load_lambda(); L = lam.shape[1]
g = m.load_gamma(zips=zips, L=L)
site_ids, _, _ = e.load_sites("Manhattan Ambulance Bases_nJ300.csv")
d = e.load_delta(zips, site_ids, "Manhattan_ambulance_to_demand_theoreticaldistance_nJ300.csv")
lam = lam[:, :L]; W = lam * g[:, :L]; nI, nJ = d.shape; calls = lam.sum()
lt = W.sum(1); th = W.sum(0) / lt.sum()
el = np.abs(W - th[None, :] * lt[:, None]).sum(0)
jof = {int(c): k for k, c in enumerate(site_ids)}
env = gp.Env(empty=True); env.setParam("OutputFlag", 0); env.setParam("Threads", 8); env.start()

def beta(l, X):
    # min_c sum_i a_il |d_i(X) - c|, a_il = |w_il - theta_l lt_i|; c = weighted median
    a = np.abs(W[:, l] - th[l] * lt); dX = d[:, X].min(1)
    o = np.argsort(dX); cw = np.cumsum(a[o]); c = dX[o][np.searchsorted(cw, cw[-1] / 2)]
    return float((a * np.abs(dX - c)).sum())

def pmed(w, k):
    md = gp.Model(env=env); x = md.addVars(nJ, vtype=GRB.BINARY); z = md.addVars(nI, nJ)
    md.setObjective(gp.quicksum(w[i] * d[i, j] * z[i, j] for i in range(nI) for j in range(nJ)))
    md.addConstrs(z.sum(i, "*") == 1 for i in range(nI))
    md.addConstrs(z[i, j] <= x[j] for i in range(nI) for j in range(nJ))
    md.addConstr(x.sum() == k); md.Params.MIPGap = 1e-6; md.optimize()
    return [j for j in range(nJ) if x[j].X > 0.5]

print("a priori bound (max delta) per call: %.2f" % (d.max() * el.sum() / calls), flush=True)
rows = []
for P in (30, 60, 90):
    lay = pd.read_csv(os.path.join(R, f"P={P}", "full availability", "Static m(p)=0", "static_layout.csv"))
    X0 = sorted({jof[int(c)] for c in lay["site_CLUSTER_ID"]})
    D0 = d[:, X0].min(1).max()
    Xl = [pmed(W[:, l], P) for l in range(L)]
    Dl = np.array([d[:, X].min(1).max() for X in Xl])
    b = 0.5 * (el * (D0 + Dl)).sum() / calls
    bw = sum(beta(l, X0) + beta(l, Xl[l]) for l in range(L)) / calls
    rows.append(dict(P=P, D0=D0, Dl_mean=Dl.mean(), Dl_max=Dl.max(), bound_per_call=b, weighted_bound_per_call=bw))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
