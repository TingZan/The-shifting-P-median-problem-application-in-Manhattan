# Why is relocation worthless under full availability?  Compare, for each
# interval, the optimal p-median with the optimal static layout, and measure how
# much the spatial pattern of the weights w_il = lam_il * gamma_il changes.
import importlib.util, os, sys
import numpy as np, pandas as pd
import gurobipy as gp
from gurobipy import GRB

WT = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(WT, "41 Case study grid500m qp=300")
os.chdir(WT); sys.path.insert(0, WT)
spec = importlib.util.spec_from_file_location("estdh_t", os.path.join(WT, "ESTDH_T_Exogeous.py"))
estdh_t = importlib.util.module_from_spec(spec); spec.loader.exec_module(estdh_t)
milp = estdh_t.milp
zips, _, _, lam = milp.load_lambda(); L = lam.shape[1]
gamma = milp.load_gamma(zips=zips, L=L)
site_ids, _, _ = estdh_t.load_sites("Manhattan Ambulance Bases_nJ300.csv")
delta = estdh_t.load_delta(zips, site_ids, "Manhattan_ambulance_to_demand_theoreticaldistance_nJ300.csv")
lam, gamma = lam[:, :L], gamma[:, :L]
W = lam * gamma; nI, nJ = delta.shape; j_of = {int(c): j for j, c in enumerate(site_ids)}

# 1) spatial pattern of the weights
share = W / W.sum(0, keepdims=True); day = W.sum(1) / W.sum()
tv = 0.5 * np.abs(share - day[:, None]).sum(0)
lshare = lam / lam.sum(0, keepdims=True); lday = lam.sum(1) / lam.sum()
tvl = 0.5 * np.abs(lshare - lday[:, None]).sum(0)
print("TV distance of interval weight shares from daily shares: mean %.3f max %.3f (lambda only: mean %.3f max %.3f)"
      % (tv.mean(), tv.max(), tvl.mean(), tvl.max()))
print("corr of interval shares with daily shares: min %.3f" % min(np.corrcoef(share[:, l], day)[0, 1] for l in range(L)))
print("gamma: node-wise ratio max/min over day, median %.2f; cross-node CV of gamma per interval, mean %.3f"
      % (np.median(gamma.max(1) / gamma.min(1)), (gamma.std(0) / gamma.mean(0)).mean()))

env = gp.Env(empty=True); env.setParam("OutputFlag", 0); env.setParam("Threads", 8); env.start()
def pmed(w, k):
    m = gp.Model(env=env); x = m.addVars(nJ, vtype=GRB.BINARY); z = m.addVars(nI, nJ)
    m.setObjective(gp.quicksum(w[i] * delta[i, j] * z[i, j] for i in range(nI) for j in range(nJ)))
    m.addConstrs(z.sum(i, "*") == 1 for i in range(nI)); m.addConstrs(z[i, j] <= x[j] for i in range(nI) for j in range(nJ))
    m.addConstr(x.sum() == k); m.Params.MIPGap = 1e-6; m.optimize()
    return m.ObjVal, {j for j in range(nJ) if x[j].X > 0.5}

for P in (30, 60, 90):
    df = pd.read_csv(os.path.join(R, f"P={P}", "full availability", "Static m(p)=0", "static_layout.csv"), index_col=0)
    S = sorted({j_of[int(c)] for c in df["site_CLUSTER_ID"]})
    dS = delta[:, S].min(1)
    gaps, same = [], []
    for l in range(L):
        o, sites = pmed(W[:, l], P)
        st = float((W[:, l] * dS).sum())
        gaps.append((st - o) / st * 100); same.append(len(sites & set(S)))
    gaps = np.array(gaps)
    print(f"P={P}: static sites {len(S)}; per-interval loss of static layout vs interval optimum: mean {gaps.mean():.2f}% "
          f"median {np.median(gaps):.2f}% max {gaps.max():.2f}% (interval {gaps.argmax()/2:.1f}h); "
          f"sites shared with static layout: min {min(same)}/{P}, mean {np.mean(same):.1f}")
