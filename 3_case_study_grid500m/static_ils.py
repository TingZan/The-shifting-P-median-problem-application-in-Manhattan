# Iterated local search for the static m_p = 0 layout (same data and objective
# as static_full_day_optimum.py).  Neighbourhood: move one ambulance to any
# site (best improvement); perturbation: move k random ambulances to random
# sites.  Usage: python static_ils.py P setting start.csv out.csv seconds [seed]
import importlib.util, os, sys, time
import numpy as np, pandas as pd

WT = os.path.dirname(os.path.abspath(__file__))
os.chdir(WT); sys.path.insert(0, WT)
spec = importlib.util.spec_from_file_location("estdh_t", os.path.join(WT, "ESTDH_T_Exogeous.py"))
estdh_t = importlib.util.module_from_spec(spec); spec.loader.exec_module(estdh_t)
milp = estdh_t.milp

P = int(sys.argv[1]); setting = sys.argv[2]; start = sys.argv[3]; out = sys.argv[4]
budget = float(sys.argv[5]); seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0
avail = {"exogenous": "availability_A2_plus60.csv", "full": "availability_all_ones_90.csv"}[setting]
zips, _, _, lam = milp.load_lambda(); L = lam.shape[1]
gamma = milp.load_gamma(zips=zips, L=L)
site_ids, _, _ = estdh_t.load_sites("Manhattan Ambulance Bases_nJ300.csv")
delta = estdh_t.load_delta(zips, site_ids, "Manhattan_ambulance_to_demand_theoreticaldistance_nJ300.csv")
A = milp.load_availability(os.path.join(WT, avail), P=P, L=L)[:, :L].astype(bool)
lam, gamma = lam[:, :L], gamma[:, :L]
W = lam * gamma
nI, nJ = delta.shape
dT = delta.T[:, :, None]                       # (J, I, 1)
j_of = {int(c): j for j, c in enumerate(site_ids)}
rng = np.random.default_rng(seed)

df = pd.read_csv(start, index_col=0)
lay = np.array([j_of[{int(float(c)) for c in df.loc[f"amb_{p}"].dropna()}.pop()] for p in range(P)])

def obj(lay):
    D = np.full((nI, L), np.inf)
    for p in range(P):
        D[:, A[p]] = np.minimum(D[:, A[p]], delta[:, [lay[p]]])
    return float((W * D).sum())

def local_search(lay, cur):
    while True:
        best = (cur, None, None)
        for p in rng.permutation(P):
            D = np.full((nI, L), np.inf)
            for q in range(P):
                if q != p:
                    D[:, A[q]] = np.minimum(D[:, A[q]], delta[:, [lay[q]]])
            act = A[p]
            base = float((W[:, ~act] * D[:, ~act]).sum())
            c = (W[None][:, :, act] * np.minimum(D[None][:, :, act], dT)).sum(axis=(1, 2)) + base
            j = int(np.argmin(c))
            if c[j] < best[0] - 1e-6:
                best = (float(c[j]), p, j)
        if best[1] is None:
            return lay, cur
        lay = lay.copy(); lay[best[1]] = best[2]; cur = best[0]

t0 = time.time()
cur = obj(lay); print(f"start {cur:.4f}", flush=True)
best_lay, best = local_search(lay, cur)
print(f"LS {best:.4f}  ({time.time() - t0:.0f}s)", flush=True)
it = 0
while time.time() - t0 < budget:
    it += 1
    trial = best_lay.copy()
    k = int(rng.integers(2, max(3, P // 6) + 1))
    for p in rng.choice(P, size=k, replace=False):
        trial[p] = int(rng.integers(nJ))
    trial, val = local_search(trial, obj(trial))
    if val < best - 1e-6:
        best_lay, best = trial, val
        print(f"ILS iter {it}: {best:.4f}  ({time.time() - t0:.0f}s)", flush=True)
print(f"final {best:.4f} after {it} perturbations, avg {best / lam.sum():.4f} min", flush=True)

traj = pd.DataFrame({str(l): [(int(site_ids[best_lay[p]]) if A[p, l] else "") for p in range(P)]
                     for l in range(L)}, index=[f"amb_{p}" for p in range(P)])
traj.index.name = "ambulance"
chk = float((lam * estdh_t.compute_global_tt_table(traj, gamma, delta, site_ids, L)).sum())
assert abs(chk - best) < 1e-6 * best, (chk, best)
traj.to_csv(out)
print(f"exact re-evaluation {chk:.4f} -> {out}")
