# Descriptive analysis of the factorial design with the expected average
# response time (one value per run and heuristic): sum-of-squares shares,
# marginal means, interaction means.  No F tests.
import os, re, itertools, json, sys
import numpy as np, pandas as pd

d = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "factorial_expected.csv"))
assert len(d) == 81, len(d)

def ss_decomp(df, factors, y="T"):
    """Full factorial decomposition with one observation per cell."""
    gm = df[y].mean(); tot = ((df[y] - gm) ** 2).sum(); out = {}
    eff = {}
    for k in range(1, len(factors) + 1):
        for S in itertools.combinations(factors, k):
            mean_S = df.groupby(list(S))[y].transform("mean")
            # effect = mean_S - sum of lower-order effects - gm
            e = mean_S - gm
            for k2 in range(1, k):
                for S2 in itertools.combinations(S, k2):
                    e = e - eff[S2]
            eff[S] = e
            out["x".join(S)] = (e ** 2).sum() / tot * 100
    return out, tot

res = {}
for meth in ["S", "T", "TS"]:
    sub = d[d.method == meth]
    sh, tot = ss_decomp(sub, ["P", "q", "m"])
    res[meth] = dict(shares=sh,
                     margP=sub.groupby("P")["T"].mean().round(2).to_dict(),
                     margQ=sub.groupby("q")["T"].mean().round(2).to_dict(),
                     margM=sub.groupby("m")["T"].mean().round(3).to_dict(),
                     overall=round(sub["T"].mean(), 3),
                     PQ=sub.groupby(["P", "q"])["T"].mean().round(2).unstack().to_dict(),
                     PM=sub.groupby(["P", "m"])["T"].mean().round(3).unstack().to_dict(),
                     used_by_m=sub.groupby("m").used.mean().round(1).to_dict(),
                     time_by_P=sub.groupby("P").time.mean().round(1).to_dict(),
                     mean_time=round(sub.time.mean(), 1))
sh, tot = ss_decomp(d, ["method", "P", "q", "m"])
res["joint"] = sh
res["method_by_P"] = d.groupby(["P", "method"])["T"].mean().round(2).unstack().to_dict()
for k, v in res.items():
    print(k, json.dumps(v, default=str))
