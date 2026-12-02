# -*- coding: utf-8 -*-
"""
Analysis of the 500 m grid case study (case_study_grid.py): tables, figures
and the numbers quoted in the text, written to OUT_ROOT/analysis/.

  data_case_grid.csv          every ESTDH run (P, setting, method, m_p, eps)
  static_case_grid.csv        static benchmarks: MIP incumbent, local-search
                              improvement, bound, status
  fleet_curve_full.csv        exact static optimum under full availability
                              (classical p-median) for P = 10..120
  interval_profile_P*.csv     per-interval response times and unavailability
  numbers_case_grid.txt       every derived number used in the text
  case_grid_tables.tex        LaTeX tables (main text and appendix)
  case_grid_*.pdf/png         figures

Run:  python case_study_grid_analysis.py
"""
import importlib.util
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(SCRIPT_DIR, "41 Case study grid500m qp=300")
OUT = os.path.join(OUT_ROOT, "analysis")
FLEETS = [30, 60, 90]
M_LEVELS = [0, 1, 2, 3, 5, 10, 25]
EPS = [0.0, 0.01, 0.1]
SETTINGS = {"exogenous": "exogenous availability", "full": "full availability"}
AVAIL_CSV = {"exogenous": "availability_A2_plus60.csv", "full": "availability_all_ones_90.csv"}
METHODS = ["T", "S", "TS"]
NAME = {"T": "ESTDH-T", "S": "ESTDH-S", "TS": "ESTDH-TS"}
EPS_MAIN = 0.1

# Figure style of the paper (ESTDH_three_method_figure.py): validated
# categorical slots in fixed order, one marker shape per series.
COL = {"T": "#2a78d6", "S": "#eb6834", "TS": "#1baf7a"}
MRK = {"T": "o", "S": "s", "TS": "^"}
EPS_STYLE = {0.0: ("#2a78d6", "o"), 0.01: ("#eb6834", "s"), 0.1: ("#1baf7a", "^")}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 9.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED})

NUMBERS = []


def note(key, value):
    NUMBERS.append(f"{key} = {value}")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPT_DIR, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------- data
estdh_t = _load("ESTDH_T_Exogeous.py", "estdh_t")
milp = estdh_t.milp
_cwd = os.getcwd()
os.chdir(SCRIPT_DIR)
ZIPS, _, _, LAM = milp.load_lambda()
L = LAM.shape[1]
GAMMA = milp.load_gamma(zips=ZIPS, L=L)[:, :L]
LAM = LAM[:, :L]
SITE_IDS, SLON, SLAT = estdh_t.load_sites("Manhattan Ambulance Bases_nJ300.csv")
DELTA = estdh_t.load_delta(ZIPS, SITE_IDS, "Manhattan_ambulance_to_demand_theoreticaldistance_nJ300.csv")
A_ALL = {s: milp.load_availability(os.path.join(SCRIPT_DIR, f), P=90, L=L)[:, :L]
         for s, f in AVAIL_CSV.items()}
os.chdir(_cwd)
CALLS = float(LAM.sum())
N_NODES, N_SITES = DELTA.shape
J_OF = {int(c): j for j, c in enumerate(SITE_IDS)}


def setting_dir(P, s):
    return os.path.join(OUT_ROOT, f"P={P}", SETTINGS[s])


def run_dir(P, s, method, m, eps):
    return os.path.join(setting_dir(P, s), NAME[method],
                        f"m(p)={m} penalty={0 if m == 0 else f'{eps:g}'}")


def load_runs():
    rows = []
    for P in FLEETS:
        for s in SETTINGS:
            for M in METHODS:
                d = pd.read_csv(os.path.join(setting_dir(P, s), NAME[M], "sweep_summary.csv"))
                d["P"], d["setting"], d["method"] = P, s, M
                if M == "T":
                    d["gap"] = d["max_window_mip_gap"]
                    d["limited"] = d["windows_time_limited"].fillna(0)
                    d["restr"] = np.nan
                else:
                    d["gap"] = d["max_zonal_mip_gap"]
                    d["limited"] = d["zones_time_limited"].fillna(0)
                    d["restr"] = 100 * (d["zonal_model_objective"] - d["objective"]) / d["objective"]
                rows.append(d[["P", "setting", "method", "m_p", "penalty", "relocation_budget_total",
                               "relocations_used", "objective", "avg_response_time_min", "gap",
                               "limited", "restr", "solve_runtime_s", "wall_time_s"]])
    d = pd.concat(rows, ignore_index=True)
    d = d.rename(columns={"avg_response_time_min": "rt", "penalty": "eps",
                          "relocations_used": "moves", "relocation_budget_total": "budget"})
    assert not d.duplicated(["P", "setting", "method", "m_p", "eps"]).any()
    return d


def at(d, eps):
    """Runs at penalty eps; the m_p = 0 run (solved once) belongs to every eps."""
    return d[(d["eps"] == eps) | (d["m_p"] == 0)].sort_values("m_p")


def best_row(d):
    """Smallest budget whose response time is within 0.005 min (the
    reported precision) of the best of the runs in d."""
    d = d.sort_values("m_p")
    return d[d["rt"] <= d["rt"].min() + 0.005].iloc[0]


def traj_layout(path, P, A):
    """Site index per ambulance of a static (m_p = 0) trajectory."""
    df = pd.read_csv(path, index_col=0)
    lay = []
    for p in range(P):
        s = {int(float(c)) for c in df.loc[f"amb_{p}"].dropna()}
        assert len(s) == 1, (path, p, s)
        lay.append(J_OF[s.pop()])
    return np.array(lay)


def tt_table(path):
    """gamma_il * delta to the nearest available ambulance under a plan."""
    traj = pd.read_csv(path, index_col=0)
    traj.columns = [str(c) for c in traj.columns]
    return estdh_t.compute_global_tt_table(traj, GAMMA, DELTA, SITE_IDS, L)


def pmedian_full(P):
    """Static optimum under full availability = classical p-median with
    weights sum_l lambda_il gamma_il delta_ij (exact, seconds)."""
    import gurobipy as gp
    from gurobipy import GRB
    w = (LAM * GAMMA).sum(1)[:, None] * DELTA
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model(env=env) as m:
            m.Params.Threads = 2
            m.Params.MIPGap = 0
            y = m.addVars(N_SITES, vtype=GRB.INTEGER, lb=0, ub=P)
            z = m.addVars(N_NODES, N_SITES, lb=0)
            m.addConstr(y.sum() == P)
            m.addConstrs(z.sum(i, "*") == 1 for i in range(N_NODES))
            m.addConstrs(z[i, j] <= y[j] for i in range(N_NODES) for j in range(N_SITES))
            m.setObjective(gp.quicksum(w[i, j] * z[i, j] for i in range(N_NODES)
                                       for j in range(N_SITES)))
            m.optimize()
            assert m.Status == GRB.OPTIMAL
            return m.ObjVal, m.ObjBound, int(sum(1 for j in range(N_SITES) if y[j].X > 0.5))


def load_static():
    rows = []
    for P in FLEETS:
        for s in SETTINGS:
            sd = os.path.join(setting_dir(P, s), "Static m(p)=0")
            f = os.path.join(sd, "static_summary.csv")
            if not os.path.isfile(f):
                continue
            r = pd.read_csv(f).iloc[0]
            row = {"P": P, "setting": s, "mip_obj": r["objective"], "bound": r["best_bound"],
                   "mip_gap": r["mip_gap"], "status": r["status"], "runtime_s": r["runtime_s"],
                   "traj": os.path.join(sd, "static_trajectory.csv"), "source": "MIP"}
            ils = os.path.join(sd, "static_ils_trajectory.csv")
            if os.path.isfile(ils):
                tt = tt_table(ils)
                obj = float((LAM * tt).sum())
                row["ils_obj"] = obj
                if obj < row["mip_obj"] - 1e-6:
                    row["traj"], row["source"] = ils, "MIP+LS"
            if s == "full":
                pm, pb, _ = pmedian_full(P)
                row["pmedian_obj"] = pm
                # the p-median is the exact static optimum under full availability
                row["bound"] = max(row["bound"], pb)
            obj = float((LAM * tt_table(row["traj"])).sum())
            row["obj"] = obj
            row["rt"] = obj / CALLS
            row["bound_rt"] = row["bound"] / CALLS
            row["gap_best"] = (obj - row["bound"]) / obj
            lay = traj_layout(row["traj"], P, A_ALL[s][:P])
            row["sites"] = len(set(lay))
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------- availability stats
def availability_stats():
    out = []
    tot = LAM.sum(0)
    hi = tot >= np.median(tot)
    for P in FLEETS:
        a = A_ALL["exogenous"][:P]
        spells = []
        for p in range(P):
            r = 0
            for v in list(a[p]) + [1]:
                if v == 0:
                    r += 1
                elif r:
                    spells.append(r)
                    r = 0
        out.append({"P": P, "unavail_pct": 100 * (1 - a.mean()),
                    "avail_min": int(a.sum(0).min()), "avail_max": int(a.sum(0).max()),
                    "amb_avail_min_pct": 100 * a.mean(1).min(),
                    "amb_avail_max_pct": 100 * a.mean(1).max(),
                    "spell_min": min(spells), "spell_max": max(spells),
                    "spell_mean": float(np.mean(spells)),
                    "unavail_low_demand_pct": 100 * (1 - a[:, ~hi].mean()),
                    "unavail_high_demand_pct": 100 * (1 - a[:, hi].mean())})
    return pd.DataFrame(out)


# --------------------------------------------------------- fleet curve
def fleet_curve():
    rows = []
    for P in list(range(10, 125, 5)):
        obj, bound, sites = pmedian_full(P)
        rows.append({"P": P, "obj": obj, "rt": obj / CALLS, "sites": sites})
    return pd.DataFrame(rows)


def equivalent_fleet(curve, rt):
    """Fleet size whose optimal static deployment under full availability
    attains response time rt (linear interpolation in 1/sqrt(P), the scaling
    of the p-median's average distance in continuous approximation)."""
    x = 1 / np.sqrt(curve["P"].to_numpy(float))
    y = curve["rt"].to_numpy()
    order = np.argsort(x)
    xs = np.interp(rt, y[order], x[order]) if y.min() <= rt <= y.max() else np.nan
    return float(1 / xs ** 2) if xs == xs else np.nan


# ------------------------------------------------------ interval profile
def interval_profile(P, runs, static):
    a = A_ALL["exogenous"][:P]
    st_e = static[(static.P == P) & (static.setting == "exogenous")].iloc[0]
    st_f = static[(static.P == P) & (static.setting == "full")].iloc[0]
    calls_l = LAM.sum(0)
    prof = pd.DataFrame({"interval": range(L), "calls": calls_l,
                         "unavailable": P - a.sum(0)})
    plans = {"static_exog": st_e["traj"], "static_full": st_f["traj"]}
    d = at(runs[(runs.P == P) & (runs.setting == "exogenous")], EPS_MAIN)
    for M in METHODS:
        dm = d[d.method == M]
        best = best_row(dm)
        plans[f"{M}_best"] = os.path.join(run_dir(P, "exogenous", M, int(best.m_p), EPS_MAIN),
                                          "estdh_ambulance_trajectory.csv")
        note(f"P{P}_{M}_best_m", int(best.m_p))
    plans["T_m0"] = os.path.join(run_dir(P, "exogenous", "T", 0, 0), "estdh_ambulance_trajectory.csv")
    tts = {}
    for k, path in plans.items():
        tt = tt_table(path)
        tts[k] = tt
        prof[f"Z_{k}"] = (LAM * tt).sum(0)
        prof[f"rt_{k}"] = prof[f"Z_{k}"] / calls_l
    return prof, tts


def weighted_quantile(values, weights, q):
    v, w = values.ravel(), weights.ravel()
    o = np.argsort(v)
    c = np.cumsum(w[o]) / w.sum()
    return float(v[o][np.searchsorted(c, q)])


# --------------------------------------------------- relocation behaviour
def relocation_stats(P, m, eps, setting="exogenous", method="T"):
    led = pd.read_csv(os.path.join(run_dir(P, setting, method, m, eps), "estdh_relocation_ledger.csv"))
    led = led[led["event"].isin(["relocate", "stay"])].copy()
    mv = led[led["event"] == "relocate"].copy()
    lon = dict(zip([int(c) for c in SITE_IDS], SLON))
    lat = dict(zip([int(c) for c in SITE_IDS], SLAT))

    def km(a, b):
        p1, p2 = math.radians(lat[a]), math.radians(lat[b])
        dp, dl = p2 - p1, math.radians(lon[b] - lon[a])
        h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2 * 6371.0 * math.asin(math.sqrt(h))

    mv["km"] = [km(int(f), int(t)) for f, t in zip(mv["from_node"], mv["to_node"])]
    per_amb = mv.groupby("ambulance").size().reindex([f"amb_{p}" for p in range(P)], fill_value=0)
    after_busy_moves = float((mv["unavailable_intervals_skipped"] > 0).mean()) if len(mv) else np.nan
    after_busy_trans = float((led["unavailable_intervals_skipped"] > 0).mean())
    # moves by time of day (interval at which the new site is first used)
    mv["to_l"] = mv["transition"].str.split("->").str[1].astype(int)
    zone = pd.read_csv(os.path.join(SCRIPT_DIR, "Manhattan Ambulance Bases_nJ300.csv")).set_index("CLUSTER_ID")["Zone"]
    cross = float((zone.reindex(mv["from_node"].astype(int)).to_numpy()
                   != zone.reindex(mv["to_node"].astype(int)).to_numpy()).mean()) if len(mv) else np.nan
    return {"P": P, "m_p": m, "eps": eps, "method": method, "moves": len(mv),
            "moves_per_amb_mean": per_amb.mean(), "moves_per_amb_max": int(per_amb.max()),
            "ambs_moving": int((per_amb > 0).sum()),
            "km_median": float(mv["km"].median()) if len(mv) else np.nan,
            "km_mean": float(mv["km"].mean()) if len(mv) else np.nan,
            "km_p90": float(mv["km"].quantile(0.9)) if len(mv) else np.nan,
            "cross_district_share": cross,
            "share_moves_after_busy": after_busy_moves,
            "share_transitions_after_busy": after_busy_trans}, mv


# ------------------------------------------------------------- tables
def sc(x):
    return x


def fmt_time(s):
    return f"{s:,.0f}".replace(",", "{,}")


def method_table(runs, P, s, eps, label, caption, s_limit_note=True):
    d = at(runs[(runs.P == P) & (runs.setting == s)], eps)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{threeparttable}", r"\begin{tabular}{l r r r r r r}", r"\toprule",
             r"Method & $m_p$ & Avg.\ RT & Solve time\tnote{a} & Gap\tnote{b} & Reloc.\ & Restr.\tnote{c} \\",
             r" & & (min) & (s) & (\%) & used/all. & cost (\%) \\"]
    limited = False
    for M in METHODS:
        lines.append(r"\midrule")
        for k, (_, r) in enumerate(d[d.method == M].iterrows()):
            gap = f"{100 * r['gap']:.2f}"
            if r["limited"] > 0:
                gap += r"$^\dagger$"
                limited = True
            restr = "--" if pd.isna(r["restr"]) else f"{r['restr']:.1f}"
            lines.append(f"{NAME[M] if k == 0 else ''} & {int(r.m_p)} & {r.rt:.2f} & "
                         f"{fmt_time(r.solve_runtime_s)} & {gap} & {int(r.moves)}/{int(r.budget)} & {restr} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}", r"\footnotesize",
              r"\item[a] Total Gurobi solve time over all windows (resp.\ districts, district-windows).",
              r"\item[b] Largest MIP gap of any window (resp.\ district, district-window); target $\le 1\%$. It is not an optimality gap for the region-wide SPMP.",
              r"\item[c] Decompositions with districts only: $100\times(Z_{\text{district}}-Z_{\text{global}})/Z_{\text{global}}$."]
    if limited:
        lines.append(r"\item[$\dagger$] At least one window or district reached its time limit before the 1\% gap; the largest gap attained is reported.")
    lines += [r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}", ""]
    return "\n".join(lines)


def compact_table(runs, static):
    """Main text: response time of the three methods for every P and m_p
    (exogenous availability, eps = 0.1), static benchmark below."""
    d = at(runs[runs.setting == "exogenous"], EPS_MAIN)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             r"\caption{Average response time (min) of the three decompositions under exogenous availability ($\epsilon=0.1$). The best value in each column block is in bold. The last two rows give the best static deployment found and the lower bound of the static benchmark.}",
             r"\label{tab:grid_methods}", r"\begin{threeparttable}",
             r"\setlength{\tabcolsep}{4.5pt}",
             r"\begin{tabular}{r ccc ccc ccc}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{$P={P}$}}" for P in FLEETS) + r" \\",
             r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}",
             r"$m_p$ & " + " & ".join(["T & S & TS"] * 3) + r" \\", r"\midrule"]
    best = {(P): d[d.P == P]["rt"].min() for P in FLEETS}
    for m in M_LEVELS:
        cells = [str(m)]
        for P in FLEETS:
            for M in METHODS:
                r = d[(d.P == P) & (d.method == M) & (d.m_p == m)].iloc[0]
                v = f"{r.rt:.2f}"
                if abs(r.rt - best[P]) < 5e-3:
                    v = rf"\textbf{{{v}}}"
                if r["limited"] > 0:
                    v += r"$^\dagger$"
                cells.append(v)
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    se = static[static.setting == "exogenous"].set_index("P")
    lines.append(r"Static & " + " & ".join(
        rf"\multicolumn{{3}}{{c}}{{{se.loc[P, 'rt']:.2f}}}" if P in se.index else r"\multicolumn{3}{c}{--}"
        for P in FLEETS) + r" \\")
    lines.append(r"Bound & " + " & ".join(
        rf"\multicolumn{{3}}{{c}}{{{se.loc[P, 'bound_rt']:.2f}}}" if P in se.index else r"\multicolumn{3}{c}{--}"
        for P in FLEETS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}", r"\footnotesize",
              r"\item T, S, TS: ESTDH-T, ESTDH-S, ESTDH-TS. $^\dagger$ At least one district reached its time limit before the 1\% gap.",
              r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}", ""]
    return "\n".join(lines)


def static_table(runs, static, curve):
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             rf"\caption{{Static versus dynamic deployment ($|\mathcal N|={N_NODES}$, $|\mathcal J|={N_SITES}$, ESTDH-T with $\epsilon=0.1$).}}",
             r"\label{tab:grid_static}", r"\begin{threeparttable}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}r l rrrr rrr r@{}}", r"\toprule",
             r" & & \multicolumn{4}{c}{Best static deployment} & \multicolumn{3}{c}{ESTDH-T} & \\",
             r"\cmidrule(lr){3-6} \cmidrule(lr){7-9}",
             r"$P$ & Avail. & Avg.\ RT & Bound\tnote{a} & Gap & Sites & $m_p=0$ & Best & at $m_p$ & Change\tnote{b} \\",
             r" & & (min) & (min) & (\%) & & (min) & (min) & & (\%) \\", r"\midrule"]
    d = at(runs, EPS_MAIN)
    for s in SETTINGS:
        for P in FLEETS:
            st = static[(static.P == P) & (static.setting == s)]
            if st.empty:
                continue
            st = st.iloc[0]
            t = d[(d.P == P) & (d.setting == s) & (d.method == "T")]
            b = best_row(t)
            m0 = t[t.m_p == 0]["rt"].iloc[0]
            ch = 100 * (b.rt - st.rt) / st.rt
            lines.append(f"{P} & {'exog.' if s == 'exogenous' else 'full'} & {st.rt:.2f} & {st.bound_rt:.2f} & "
                         f"{100 * st.gap_best:.2f} & {st.sites} & {m0:.2f} & {b.rt:.2f} & {int(b.m_p)} & "
                         f"{'0.0' if abs(ch) < 0.05 else f'{ch:+.1f}'} \\\\")
        if s == "exogenous":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}", r"\footnotesize",
              r"\item[a] Lower bound of the static benchmark: no deployment without relocation attains a lower response time. Under full availability the static problem is a $p$-median problem and is solved to optimality.",
              r"\item[b] $100\times(\text{best dynamic}-\text{best static})/\text{best static}$.",
              r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}", ""]
    return "\n".join(lines)


def equivalence_table(eq):
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             r"\caption{Unavailability and relocation expressed in ambulances. $P_{\text{eq}}$ is the size of a fully available fleet whose optimal static deployment attains the same average response time.}",
             r"\label{tab:grid_equivalent}", r"\begin{threeparttable}",
             r"\begin{tabular}{r rr rr rr}", r"\toprule",
             r" & \multicolumn{2}{c}{Static, exogenous} & \multicolumn{2}{c}{ESTDH-T best, exogenous} & \multicolumn{2}{c}{Relocation recovers} \\",
             r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
             r"$P$ & RT (min) & $P_{\text{eq}}$ & RT (min) & $P_{\text{eq}}$ & ambulances & share (\%) \\", r"\midrule"]
    for _, r in eq.iterrows():
        lines.append(f"{int(r.P)} & {r.rt_static:.2f} & {r.peq_static:.1f} & {r.rt_dyn:.2f} & {r.peq_dyn:.1f} & "
                     f"{r.peq_dyn - r.peq_static:.1f} & {100 * r.recovered_share:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}", r"\footnotesize",
              r"\item Share: $(P_{\text{eq}}^{\text{dyn}}-P_{\text{eq}}^{\text{static}})/(P-P_{\text{eq}}^{\text{static}})$, the part of the ambulances lost to unavailability that relocation recovers. $P_{\text{eq}}$ is interpolated linearly in $1/\sqrt{P}$ between the exact $p$-median optima for $P=10,15,\ldots,120$.",
              r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}", ""]
    return "\n".join(lines)


def computation_table(runs):
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             r"\caption{Computational effort of the three decompositions ($m_p\ge 1$, all $\epsilon$, both availability settings): median and maximum total solve time (s), and the number of runs with a window or district stopped by its time limit.}",
             r"\label{tab:grid_time}", r"\begin{tabular}{l rrr rrr rrr}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{$P={P}$}}" for P in FLEETS) + r" \\",
             r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}",
             r"Method & " + " & ".join(["Median & Max & Lim."] * 3) + r" \\", r"\midrule"]
    for M in METHODS:
        cells = [NAME[M]]
        for P in FLEETS:
            x = runs[(runs.P == P) & (runs.method == M) & (runs.m_p > 0)]
            cells += [fmt_time(x.solve_runtime_s.median()), fmt_time(x.solve_runtime_s.max()),
                      f"{int((x['limited'] > 0).sum())}/{len(x)}"]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------- figures
def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(length=2.5, width=0.6)


def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {name}")


def fig_methods(runs, static):
    """2 x 3: rows availability, columns P; RT against m_p for the methods,
    best static deployment dashed."""
    d = at(runs, EPS_MAIN)
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), sharex=True,
                             gridspec_kw={"wspace": 0.22, "hspace": 0.28})
    x = np.arange(len(M_LEVELS))
    for r, s in enumerate(SETTINGS):
        for c, P in enumerate(FLEETS):
            ax = axes[r, c]
            for M in METHODS:
                dm = d[(d.P == P) & (d.setting == s) & (d.method == M)].set_index("m_p").loc[M_LEVELS]
                y = dm["rt"].to_numpy()
                lim = dm["limited"].to_numpy() > 0
                ax.plot(x, y, color=COL[M], lw=1.0, zorder=2)
                ax.plot(x[~lim], y[~lim], ls="none", marker=MRK[M], ms=3.6, color=COL[M], mec="none", zorder=3)
                ax.plot(x[lim], y[lim], ls="none", marker=MRK[M], ms=3.6, mfc="white", mec=COL[M], mew=0.8, zorder=4)
            st = static[(static.P == P) & (static.setting == s)]
            if not st.empty:
                ax.axhline(st.iloc[0]["rt"], color=MUTED, lw=0.8, ls=(0, (4, 2)), zorder=1)
                if s == "exogenous":
                    ax.axhspan(st.iloc[0]["bound_rt"], st.iloc[0]["rt"], color=GRID, alpha=0.6, lw=0, zorder=0)
            ax.set_title(f"({'abcdef'[3 * r + c]}) $P={P}$, {s} availability", color=TEXT, pad=4, fontsize=8.5)
            ax.set_xticks(x)
            ax.set_xticklabels([str(m) for m in M_LEVELS])
            _style(ax)
        axes[r, 0].set_ylabel("Avg. response time (min)")
    for c in range(3):
        axes[1, c].set_xlabel(r"Relocation budget $m_p$")
    handles = [Line2D([], [], color=COL[M], lw=1.0, marker=MRK[M], ms=3.6, mec="none", label=NAME[M]) for M in METHODS]
    handles.append(Line2D([], [], color=MUTED, lw=0.8, ls=(0, (4, 2)), label="best static deployment"))
    handles.append(plt.Rectangle((0, 0), 1, 1, color=GRID, alpha=0.6, label="static: bound to best found"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.93), handlelength=2.0, columnspacing=1.2, fontsize=7.8)
    _save(fig, "case_grid_methods")


def fig_tradeoff(runs, static):
    """ESTDH-T: RT against relocations per ambulance and day, every (m_p, eps),
    one panel per P; the static deployment found is the reference."""
    d = runs[(runs.setting == "exogenous") & (runs.method == "T")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), gridspec_kw={"wspace": 0.25})
    for c, P in enumerate(FLEETS):
        ax = axes[c]
        dp = d[d.P == P]
        m0 = dp[dp.m_p == 0].iloc[0]
        for eps, (col, mk) in EPS_STYLE.items():
            de = pd.concat([dp[dp.m_p == 0], dp[(dp.eps == eps) & (dp.m_p > 0)]]).sort_values("m_p")
            ax.plot(de["moves"] / P, de["rt"], color=col, lw=0.9, marker=mk, ms=3.4, mec="none",
                    label=rf"$\epsilon={eps:g}$")
        st = static[(static.P == P) & (static.setting == "exogenous")]
        if not st.empty:
            ax.axhline(st.iloc[0]["rt"], color=MUTED, lw=0.8, ls=(0, (4, 2)))
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xticks([0, 1, 2, 5, 10, 25])
        ax.set_xticklabels(["0", "1", "2", "5", "10", "25"])
        ax.set_xlim(-0.15, 30)
        ax.set_title(f"({'abc'[c]}) $P={P}$", color=TEXT, pad=4)
        _style(ax)
    axes[1].set_xlabel("Relocations used per ambulance and day")
    axes[0].set_ylabel("Avg. response time (min)")
    h, lab = axes[0].get_legend_handles_labels()
    h.append(Line2D([], [], color=MUTED, lw=0.8, ls=(0, (4, 2))))
    lab.append("best static deployment")
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.97))
    _save(fig, "case_grid_tradeoff")


def fig_profile(profiles):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw={"wspace": 0.22})
    hrs = np.arange(L + 1) / 2
    for c, P in enumerate(FLEETS):
        ax = axes[c]
        ax.set_title(f"({'abc'[c]}) $P={P}$", color=TEXT, pad=4)
        ax.set_xlabel("Time of day (h)")
        ax.set_xticks([0, 6, 12, 18, 24])
        _style(ax)
        if P not in profiles:
            continue
        pr = profiles[P]
        for key, col, ls, lab in (("rt_static_full", MUTED, (0, (2, 1.5)), "optimal static, full availability"),
                                  ("rt_static_exog", COL["S"], "-", "best static, exogenous"),
                                  ("rt_T_best", COL["T"], "-", "ESTDH-T best, exogenous")):
            y = pr[key].to_numpy()
            ax.step(hrs, np.append(y, y[-1]), where="post", color=col, lw=0.9, ls=ls, label=lab)
    axes[0].set_ylabel("Avg. response time (min)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.98))
    _save(fig, "case_grid_profile")


def fig_fleet(curve, static, runs, eq):
    """(a) Response time against fleet size: exact static optimum under full
    availability (curve) and the plans under exogenous availability, each
    projected horizontally onto the curve at its equivalent fleet size.
    (b) Fleet accounting: effective fleet of the static deployment, ambulances
    recovered by relocation, ambulances still lost to unavailability."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.3})
    ax.plot(curve["P"], curve["rt"], color=MUTED, lw=1.0, zorder=2)
    ax.annotate("optimal static, full availability", xy=(17, float(np.interp(17, curve["P"], curve["rt"]))),
                xytext=(30, 23.5), ha="left", va="center", fontsize=7.5, color=MUTED,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    eqi = eq.set_index("P") if not eq.empty else pd.DataFrame()
    for P in FLEETS:
        if P not in eqi.index:
            continue
        r = eqi.loc[P]
        for rt, pe, col, mk in ((r.rt_static, r.peq_static, COL["S"], "s"), (r.rt_dyn, r.peq_dyn, COL["T"], "o")):
            ax.plot([pe, P], [rt, rt], color=col, lw=0.8, ls=(0, (2, 1.5)), zorder=1)
            ax.plot([pe], [rt], ls="none", marker=mk, ms=4, mfc="white", mec=col, mew=0.9, zorder=3)
            ax.plot([P], [rt], ls="none", marker=mk, ms=4.5, color=col, mec="none", zorder=3)
        ax.annotate(f"$P_{{eq}}={r.peq_static:.1f}$", (r.peq_static, r.rt_static), xytext=(4, 3),
                    textcoords="offset points", ha="left", va="bottom", fontsize=7, color=TEXT)
    ax.set_xlim(10, 120)
    ax.set_xlabel("Fleet size $P$")
    ax.set_ylabel("Avg. response time (min)")
    ax.set_title("(a) Response time and equivalent fleet size", color=TEXT, pad=4)
    _style(ax)
    h = [Line2D([], [], color=COL["S"], marker="s", ms=4.5, ls="none", mec="none", label="best static, exogenous"),
         Line2D([], [], color=COL["T"], marker="o", ms=4.5, ls="none", mec="none", label="ESTDH-T best, exogenous"),
         Line2D([], [], color=MUTED, marker="o", ms=4, ls=(0, (2, 1.5)), mfc="white", lw=0.8,
                label="same response time, full availability")]
    ax.legend(handles=h, frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.82))
    # (b) fleet accounting, one horizontal bar per fleet size
    ys = [P for P in FLEETS if P in eqi.index]
    segs = (("effective fleet, static", "#b9b8b3"), ("recovered by relocation", COL["T"]),
            ("lost to unavailability", COL["S"]))
    for k, P in enumerate(ys):
        r = eqi.loc[P]
        vals = [r.peq_static, r.peq_dyn - r.peq_static, P - r.peq_dyn]
        left = 0
        for (lab, col), v in zip(segs, vals):
            bx.barh(k, v, left=left, height=0.55, color=col, edgecolor="white", lw=1.0, label=lab if k == 0 else None)
            if v >= 3:
                bx.text(left + v / 2, k, f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if col != "#b9b8b3" else TEXT)
            left += v
    bx.set_yticks(range(len(ys)))
    bx.set_yticklabels([f"$P={P}$" for P in ys])
    bx.invert_yaxis()
    bx.set_xlabel("Ambulances")
    bx.set_title("(b) Fleet accounting under exogenous availability", color=TEXT, pad=4)
    _style(bx)
    bx.grid(axis="y", visible=False)
    bx.grid(axis="x", color=GRID, lw=0.5)
    bx.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.5), ncol=2)
    _save(fig, "case_grid_fleet")


def penalty_figures():
    fig = _load("ESTDH_three_method_figure.py", "three_method_figure")
    for P in FLEETS:
        fig.FOLDERS = {NAME[M]: [os.path.join(setting_dir(P, "exogenous"), NAME[M])] for M in METHODS}
        fig.SERIES = {e: v for e, v in fig.SERIES.items() if e in EPS}
        fig.OUT = os.path.join(OUT, f"case_grid_penalty_P{P}")
        fig.main()
        plt.close("all")


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    runs = load_runs()
    runs.to_csv(os.path.join(OUT, "data_case_grid.csv"), index=False)
    static = load_static()
    static.drop(columns=["traj"]).to_csv(os.path.join(OUT, "static_case_grid.csv"), index=False)
    av = availability_stats()
    av.to_csv(os.path.join(OUT, "availability_stats.csv"), index=False)
    curve = fleet_curve()
    curve.to_csv(os.path.join(OUT, "fleet_curve_full.csv"), index=False)

    # instance
    dmin = DELTA.min(1)
    note("nodes", N_NODES)
    note("calls_per_day", round(CALLS, 2))
    note("distinct_nearest_sites", len(set(DELTA.argmin(1))))
    note("ideal_bound_rt (every call from nearest site)", round(float((LAM * GAMMA * dmin[:, None]).sum()) / CALLS, 3))
    for _, r in av.iterrows():
        note(f"avail_P{int(r.P)}", r.round(2).to_dict())

    # value of relocation
    d = at(runs, EPS_MAIN)
    for s in SETTINGS:
        for P in FLEETS:
            for M in METHODS:
                x = d[(d.P == P) & (d.setting == s) & (d.method == M)]
                m0 = x[x.m_p == 0]["rt"].iloc[0]
                b = best_row(x)
                note(f"{s}_P{P}_{M}", f"m0 {m0:.2f}, best {b.rt:.2f} at m_p={int(b.m_p)} "
                     f"({100 * (b.rt - m0) / m0:+.1f}%), moves {int(b.moves)}")
    # unavailability loss and recovery (ESTDH-T, eps=0.1, and static)
    eq_rows = []
    for P in FLEETS:
        se = static[(static.P == P) & (static.setting == "exogenous")]
        sf = static[(static.P == P) & (static.setting == "full")]
        t = d[(d.P == P) & (d.method == "T")]
        te, tf = t[t.setting == "exogenous"], t[t.setting == "full"]
        note(f"P{P}_T_unavail_loss_m0", f"{te[te.m_p == 0].rt.iloc[0] - tf[tf.m_p == 0].rt.iloc[0]:.2f} min")
        if se.empty or sf.empty:
            continue
        se, sf = se.iloc[0], sf.iloc[0]
        dyn = te["rt"].min()
        loss = se.rt - sf.rt
        note(f"P{P}_static_unavail_loss", f"{loss:.2f} min ({100 * loss / sf.rt:.1f}%)")
        note(f"P{P}_relocation_recovers_of_static_loss", f"{100 * (se.rt - dyn) / loss:.0f}%")
        note(f"P{P}_dyn_vs_static", f"{100 * (dyn - se.rt) / se.rt:+.2f}% vs best static, "
             f"{100 * (dyn - se.bound_rt) / se.bound_rt:+.2f}% vs bound")
        pe_s, pe_d = equivalent_fleet(curve, se.rt), equivalent_fleet(curve, dyn)
        eq_rows.append({"P": P, "rt_static": se.rt, "peq_static": pe_s, "rt_dyn": dyn, "peq_dyn": pe_d,
                        "recovered_share": (pe_d - pe_s) / (P - pe_s)})
    eq = pd.DataFrame(eq_rows)
    eq.to_csv(os.path.join(OUT, "equivalent_fleet.csv"), index=False)

    # interval profiles and call-level distribution
    profiles = {}
    for P in FLEETS:
        if static[(static.P == P)].shape[0] < 2:
            continue
        pr, tts = interval_profile(P, runs, static)
        pr.to_csv(os.path.join(OUT, f"interval_profile_P{P}.csv"), index=False)
        profiles[P] = pr
        gain = pr["Z_static_exog"] - pr["Z_T_best"]
        loss = pr["Z_static_exog"] - pr["Z_static_full"]
        hi = pr["unavailable"] >= pr["unavailable"].quantile(2 / 3)
        note(f"P{P}_corr(gain_l, unavailable_l)", round(float(np.corrcoef(gain, pr["unavailable"])[0, 1]), 3))
        note(f"P{P}_corr(gain_l, static_loss_l)", round(float(np.corrcoef(gain, loss)[0, 1]), 3))
        note(f"P{P}_corr(gain_l, calls_l)", round(float(np.corrcoef(gain, pr["calls"])[0, 1]), 3))
        note(f"P{P}_gain_share_in_high_unavail_intervals", f"{100 * gain[hi].sum() / gain.sum():.0f}% "
             f"({int(hi.sum())} intervals)")
        note(f"P{P}_intervals_dynamic_better", int((gain > 1e-9).sum()))
        for k in ("static_full", "static_exog", "T_best", "T_m0"):
            tt = tts[k]
            note(f"P{P}_{k}_call_p50_p90", f"{weighted_quantile(tt, LAM, 0.5):.2f} / {weighted_quantile(tt, LAM, 0.9):.2f}")
        node_static = (LAM * tts["static_exog"]).sum(1) / LAM.sum(1)
        node_dyn = (LAM * tts["T_best"]).sum(1) / LAM.sum(1)
        note(f"P{P}_nodes_better/worse_dyn_vs_static",
             f"{int((node_dyn < node_static - 1e-9).sum())}/{int((node_dyn > node_static + 1e-9).sum())}")
        note(f"P{P}_unavailable_range", f"{int(pr['unavailable'].min())}-{int(pr['unavailable'].max())}")
        note(f"P{P}_static_loss_share_of_static_exog", f"{100 * loss.sum() / pr['Z_static_exog'].sum():.1f}%")

    # relocation behaviour
    rel_rows = []
    for P in FLEETS:
        for M in METHODS:
            for m in (5, 10, 25):
                r, _ = relocation_stats(P, m, EPS_MAIN, method=M)
                rel_rows.append(r)
        r, _ = relocation_stats(P, 25, 0.0)
        rel_rows.append(r)
    rel = pd.DataFrame(rel_rows)
    rel.to_csv(os.path.join(OUT, "relocation_stats.csv"), index=False)

    # marginal value of a relocation along the ESTDH-T budget path
    for P in FLEETS:
        t = at(runs[(runs.P == P) & (runs.setting == "exogenous") & (runs.method == "T")], EPS_MAIN)
        t = t.set_index("m_p")
        for a, b in ((0, 3), (3, 5), (5, 10)):
            dm = t.loc[b, "moves"] - t.loc[a, "moves"]
            dz = t.loc[a, "objective"] - t.loc[b, "objective"]
            note(f"P{P}_T_marginal_callmin_per_move m{a}->{b}", f"{dz / dm:.2f}" if dm else "n/a")

    # tables and figures
    parts = ["% Generated by case_study_grid_analysis.py -- do not edit by hand.",
             compact_table(runs, static), static_table(runs, static, curve)]
    if not eq.empty:
        parts.append(equivalence_table(eq))
    parts.append(computation_table(runs))
    parts.append("% ---- appendix ----")
    for P in FLEETS:
        for eps in EPS:
            parts.append(method_table(
                runs, P, "exogenous", eps, f"tab:grid_P{P}_eps{str(eps).replace('.', '')}",
                rf"ESTDH-T, ESTDH-S and ESTDH-TS under exogenous availability ($P={P}$, $\epsilon={eps:g}$)."))
        parts.append(method_table(
            runs, P, "full", EPS_MAIN, f"tab:grid_P{P}_full",
            rf"ESTDH-T, ESTDH-S and ESTDH-TS under full availability ($P={P}$, $\epsilon=0.1$)."))
    with open(os.path.join(OUT, "case_grid_tables.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    fig_methods(runs, static)
    fig_tradeoff(runs, static)
    if profiles:
        fig_profile(profiles)
    fig_fleet(curve, static, runs, eq)
    penalty_figures()
    with open(os.path.join(OUT, "numbers_case_grid.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(NUMBERS) + "\n")
    print("\n".join(NUMBERS))
    print(static.drop(columns=["traj"]).to_string())
    print(rel.round(3).to_string())
    print(eq.round(2).to_string())


if __name__ == "__main__":
    main()
