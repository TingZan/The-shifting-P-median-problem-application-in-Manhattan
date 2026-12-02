"""
Availability matrix 2 (A2) for the Manhattan EMS case.

Rules
-----
* L = 48 half-hour intervals over the day (same layout as availability_A.csv).
* An ambulance that becomes unavailable stays busy for at least two
  consecutive intervals (1 h). Busy spells last 2 to MAX_RUN intervals, with
  varying lengths; idle runs have no length limit.
* Each ambulance is available in at least 40% of the 48 intervals and is busy
  at least once during the day.
* In every interval, 80% to 90% of the ambulances are available, and over the
  whole day 83.82% of the ambulance-intervals are available.
* The first 30 ambulances (availability_A2.csv, P = 30) satisfy the same
  per-interval range and overall proportion on their own.

Outputs (same format as availability_A.csv / availability_A_plus60.csv)
  availability_A2.csv          30 ambulances
  availability_A2_plus60.csv   90 ambulances (first 30 rows = availability_A2)
"""
import os
import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
L = 48                # half-hour intervals
MIN_RUN = 2           # shortest busy spell (1 h)
MAX_RUN = 6           # longest busy spell (3 h)
AVAIL = 0.8382        # overall availability proportion
LO, HI = 0.80, 0.90   # availability range in every interval
MIN_AMB_AVAIL = 0.40  # each ambulance available in at least 40% of the day
N_TOTAL, N_FIRST = 90, 30
SEED = 2026


def busy_counts(n_amb, total_busy, rng):
    """Random number of busy intervals per ambulance, summing to total_busy,
    each between MIN_RUN and the 40%-availability cap."""
    cap = int(np.floor((1 - MIN_AMB_AVAIL) * L))
    w = rng.gamma(shape=2.0, scale=1.0, size=n_amb)
    k = np.clip(np.round(w / w.sum() * total_busy), MIN_RUN, cap).astype(int)
    while k.sum() != total_busy:
        p = rng.integers(n_amb)
        if k.sum() < total_busy and k[p] < cap:
            k[p] += 1
        elif k.sum() > total_busy and k[p] > MIN_RUN:
            k[p] -= 1
    return k


def generate(rng):
    busy_first = round((1 - AVAIL) * N_FIRST * L)
    busy_total = round((1 - AVAIL) * N_TOTAL * L)
    k = np.r_[busy_counts(N_FIRST, busy_first, rng),
              busy_counts(N_TOTAL - N_FIRST, busy_total - busy_first, rng)]

    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.Seed = int(rng.integers(1e6))
    b = m.addVars(N_TOTAL, L, vtype=GRB.BINARY)            # 1 = busy
    s = m.addVars(N_TOTAL, L, vtype=GRB.BINARY)            # busy spell starts
    for p in range(N_TOTAL):
        m.addConstr(b.sum(p, "*") == k[p])
        for l in range(L):
            prev = b[p, l - 1] if l > 0 else 0
            m.addConstr(s[p, l] >= b[p, l] - prev)          # start of a spell
            m.addConstr(s[p, l] <= b[p, l])
            if l > 0:
                m.addConstr(s[p, l] <= 1 - b[p, l - 1])
            # minimum spell length: a start at t keeps the unit busy until t+MIN_RUN-1
            for t in range(max(0, l - MIN_RUN + 1), l + 1):
                m.addConstr(b[p, l] >= s[p, t])
        for l in range(L - MIN_RUN + 1, L):                 # no spell cut short by midnight
            m.addConstr(s[p, l] == 0)
        for l in range(L - MAX_RUN):                        # maximum spell length
            m.addConstr(gp.quicksum(b[p, t] for t in range(l, l + MAX_RUN + 1)) <= MAX_RUN)
    for n in (N_FIRST, N_TOTAL):                            # 80%-90% available per interval
        for l in range(L):
            busy = gp.quicksum(b[p, l] for p in range(n))
            m.addConstr(busy >= int(np.ceil((1 - HI) * n)))
            m.addConstr(busy <= int(np.floor((1 - LO) * n)))
    # random objective -> random feasible placement; the weight on the starts
    # mixes short and long spells
    m.setObjective(gp.quicksum(rng.random() * b[p, l] + (rng.random() - 0.5) * s[p, l]
                               for p in range(N_TOTAL) for l in range(L)))
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"infeasible (status {m.Status})")
    return np.array([[0 if b[p, l].X > 0.5 else 1 for l in range(L)]
                     for p in range(N_TOTAL)], dtype=int)


def spells(A):
    runs = []
    for row in A:
        c = 0
        for v in list(row) + [1]:
            if v == 0:
                c += 1
            elif c:
                runs.append(c)
                c = 0
    return np.array(runs)


def check(A, name):
    r = spells(A)
    col = A.mean(axis=0)
    print(f"{name}: shape {A.shape}")
    print(f"  overall availability       {A.mean():.4f}")
    print(f"  per-interval availability  {col.min():.4f} - {col.max():.4f}")
    print(f"  per-ambulance availability {A.mean(axis=1).min():.4f} - {A.mean(axis=1).max():.4f}")
    print(f"  busy spells: {len(r)}, length counts "
          f"{dict(zip(*np.unique(r, return_counts=True)))}")
    assert r.min() >= MIN_RUN and r.max() <= MAX_RUN
    assert col.min() >= LO - 1e-9 and col.max() <= HI + 1e-9
    assert A.mean(axis=1).min() >= MIN_AMB_AVAIL and (A == 0).any(axis=1).all()


def save(A, fname):
    pd.DataFrame(A, index=[f"amb_{p}" for p in range(len(A))],
                 columns=list(range(L))).to_csv(os.path.join(SCRIPT_DIR, fname))


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    A90 = generate(rng)
    check(A90[:N_FIRST], "availability_A2.csv")
    check(A90, "availability_A2_plus60.csv")
    save(A90[:N_FIRST], "availability_A2.csv")
    save(A90, "availability_A2_plus60.csv")
