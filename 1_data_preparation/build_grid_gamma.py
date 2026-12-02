# -*- coding: utf-8 -*-
"""
Free-flow travel times and congestion multipliers for the grid demand nodes
==========================================================================
Companion to build_demand_grid.py.  Same estimator as the 44-node pipeline
(Data Process.ipynb, cell 0):

  * lognormal Fourier GLM of the dispatch travel time, one per ZIP code area
    (the dispatch records carry the ZIP code of the call, not its location,
    so E[T(t)] can only be estimated per area);
  * gamma = E[T] / max(delta_min, floor), floor = max(1 min, p5 of delta_min).

What changes with the grid: an area now contains several nodes c with
different nearest free-flow times.  E[T_zip(t)] is the expected travel time
of a random call in the area, and a random call lies at node c with
probability pi_{c,zip} (share_of_modzcta).  The area multiplier is therefore

    gamma_{zip,l} = E[T_{zip,l}] / sum_c pi_{c,zip} * delta~_c ,

so that the call-weighted mean of gamma * delta~ over the area's nodes equals
the area's observed E[T].  A node that straddles areas takes the
call-weighted mix

    gamma_{cl} = sum_zip pi_{c,zip} lam_{zip,l} gamma_{zip,l} / lam_{cl}.

Hence sum_c lam_cl gamma_cl delta~_c = sum_zip lam_{zip,l} E[T_{zip,l}]:
the expected nearest-site travel time of all calls is unchanged by the
disaggregation, and with one node per area (pi = 1) the formula reduces to
the original 44-node gamma (checked below).

Free-flow times delta_ij (300 sites x nodes):
  OD_CSV  = ArcGIS Network Analyst OD cost matrix, same network and settings
            as Manhattan_ambulance_to_demand_theoreticaldistance.csv, with
            destinations = demand_grid/demand_nodes_grid{CELL}m.csv
            (x = lon, y = lat) and destination Name = node_id.
  If OD_CSV is missing, a PROVISIONAL matrix is built from straight-line
  distance (binned-median curve of the existing 300 x 44 ArcGIS matrix), and
  every output carries the suffix "_provisional".
"""
import os
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from pyproj import Transformer
except ImportError:          # e.g. ArcGIS Pro's arcgispro-py3
    Transformer = None

CELL = int(sys.argv[1]) if len(sys.argv) > 1 else 500
HERE = os.path.dirname(os.path.abspath(__file__))
GRID = os.path.join(HERE, "demand_grid")

RAW_CSV = os.path.join(HERE, "glm_raw_travel_times.csv")
LAM_ZIP_CSV = os.path.join(HERE, "demand_matrix_ems_only_hourly.csv")
GAMMA44_CSV = os.path.join(HERE, "gamma_by_type_zipcode_hour.csv")
OD44_CSV = os.path.join(HERE, "Manhattan_ambulance_to_demand_theoreticaldistance.csv")
BASES_CSV = os.path.join(HERE, "Manhattan Ambulance Bases.csv")
TRUE_PTS_CSV = os.path.join(HERE, "EMS Demand Call.csv")
NODES_CSV = os.path.join(GRID, f"demand_nodes_grid{CELL}m.csv")
SHARE_CSV = os.path.join(GRID, f"cell_modzcta_share_grid{CELL}m.csv")
LAM_GRID_CSV = os.path.join(GRID, f"demand_matrix_grid{CELL}m.csv")
OD_CSV = os.path.join(GRID, f"Manhattan_ambulance_to_grid{CELL}m_traveltime.csv")

N_INTERVALS = 48
K_CANDIDATES = (1, 2, 3)
MIN_RECORDS = 50
B_BOOT = 200
RNG_SEED = 42
FLOOR_MIN = 1.0
FLOOR_Q = 0.05


# ----------------------------------------------------------------------
# 1. lognormal Fourier GLM per ZIP code area (identical to the notebook)
# ----------------------------------------------------------------------
def _design(hours, K):
    cols = [np.ones_like(hours)]
    for k in range(1, K + 1):
        cols += [np.sin(2 * np.pi * k * hours / 24), np.cos(2 * np.pi * k * hours / 24)]
    return np.column_stack(cols)


def _fit(h, lT, K):
    return sm.OLS(lT, _design(h, K)).fit()


def _interval_expectation(model, K):
    minutes = np.arange(24 * 60) / 60.0
    per_min = np.exp(_design(minutes, K) @ model.params + model.scale / 2.0)
    return per_min.reshape(N_INTERVALS, -1).mean(axis=1)


def fit_expected_T(raw, all_zips):
    """Areas with < MIN_RECORDS records get the mean curve of the fitted
    areas (as in the 44-node pipeline; only 10044 Roosevelt Island)."""
    fits, ET = {}, {}
    for z, sub in raw.groupby("zipcode"):
        if len(sub) < MIN_RECORDS:
            continue
        h, lT = sub["hour_of_day"].to_numpy(), np.log(sub["travel_time"].to_numpy())
        K = min(K_CANDIDATES, key=lambda k: _fit(h, lT, k).bic)
        m = _fit(h, lT, K)
        fits[z] = (K, h, lT)
        ET[z] = _interval_expectation(m, K)
    return impute(pd.DataFrame(ET).T, all_zips), fits      # (zip x L)


def impute(ET, all_zips):
    miss = [z for z in all_zips if z not in ET.index]
    for z in miss:
        ET.loc[z] = ET.mean(axis=0)
    return ET.sort_index()


# ----------------------------------------------------------------------
# 2. gamma for a set of nodes
# ----------------------------------------------------------------------
def node_gamma(ET, dmin, pi, lam_zip):
    """ET: (zip x L) E[T]; dmin: Series node -> delta_min (raw);
    pi: DataFrame [node_id, zip, pi]; lam_zip: (zip x L).
    Returns gamma_zip (zip x L), gamma_node (node x L), floor, tilde."""
    floor = max(FLOOR_MIN, float(dmin.quantile(FLOOR_Q)))
    tilde = dmin.clip(lower=floor)
    p = pi.assign(tilde=pi["node_id"].map(tilde))
    dbar = (p["pi"] * p["tilde"]).groupby(p["zip"]).sum()         # sum_c pi delta~
    g_zip = ET.loc[dbar.index].div(dbar, axis=0)
    lam = lam_zip.loc[p["zip"]].to_numpy() * p["pi"].to_numpy()[:, None]      # lam_{c,zip,l}
    gz = g_zip.loc[p["zip"]].to_numpy()
    num = pd.DataFrame(lam * gz).groupby(p["node_id"].to_numpy()).sum()
    den = pd.DataFrame(lam).groupby(p["node_id"].to_numpy()).sum()
    # interval with no calls at the node: fall back to pi-weights
    w0 = p["pi"].to_numpy()[:, None] * np.ones_like(gz)
    num0 = pd.DataFrame(w0 * gz).groupby(p["node_id"].to_numpy()).sum()
    den0 = pd.DataFrame(w0).groupby(p["node_id"].to_numpy()).sum()
    g_node = (num / den).where(den > 0, num0 / den0)
    g_node.columns = range(N_INTERVALS)
    return g_zip, g_node, floor, tilde


# ----------------------------------------------------------------------
# 3. free-flow matrices
# ----------------------------------------------------------------------
def read_od(path, dest_ids=None):
    d = pd.read_csv(path, encoding="utf-8-sig")
    d["dest"] = d["Name"].astype(str).str.split(" - ").str[1].astype(int)
    M = d.pivot_table(index="dest", columns="OriginID", values="Total_TravelTime")
    if dest_ids is not None:
        M = M.reindex(index=dest_ids)
    return M                                   # (dest x CLUSTER_ID)


if Transformer is not None:
    _to_xy = Transformer.from_crs(4326, 32618, always_xy=True).transform
else:                        # equirectangular at 40.78 N; < 0.1% error within Manhattan
    def _to_xy(lon, lat):
        return (np.asarray(lon) * 111320.0 * np.cos(np.radians(40.78)), np.asarray(lat) * 110950.0)


def straight_km(lon1, lat1, lon2, lat2):
    x1, y1 = _to_xy(lon1, lat1)
    x2, y2 = _to_xy(lon2, lat2)
    return np.hypot(x1[:, None] - x2[None, :], y1[:, None] - y2[None, :]) / 1000


def provisional_od(bases, nodes, tp, od44):
    """Median ArcGIS minutes as a function of straight-line km (40 quantile
    bins of the existing 300 x 44 matrix, linear interpolation)."""
    E44 = straight_km(tp["lon"].values, tp["lat"].values, bases.XCoord.values, bases.YCoord.values)
    T44 = od44.reindex(index=tp["MODZCTA"].values, columns=bases.CLUSTER_ID.values).to_numpy()
    e, t = E44.ravel(), T44.ravel()
    edges = np.quantile(e, np.linspace(0, 1, 41))
    k = np.clip(np.searchsorted(edges, e, side="right") - 1, 0, 39)
    xm = np.array([np.median(e[k == b]) for b in range(40)])
    ym = np.array([np.median(t[k == b]) for b in range(40)])
    xm, ym = np.r_[0.0, xm], np.r_[0.0, ym]
    f = lambda x: np.interp(x, xm, ym)
    pred = f(E44)
    print(f"[prov] binned-median curve: corr with ArcGIS {np.corrcoef(pred.ravel(), t)[0,1]:.3f}; "
          f"delta_min corr {np.corrcoef(pred.min(1), T44.min(1))[0,1]:.3f}, "
          f"mean delta_min {pred.min(1).mean():.2f} vs ArcGIS {T44.min(1).mean():.2f} min")
    E = straight_km(nodes["x"].values, nodes["y"].values, bases.XCoord.values, bases.YCoord.values)
    return pd.DataFrame(f(E), index=nodes["node_id"].values, columns=bases.CLUSTER_ID.values)


# ----------------------------------------------------------------------
def main():
    raw = pd.read_csv(RAW_CSV, dtype={"zipcode": str})
    raw["zipcode"] = raw["zipcode"].str.zfill(5).astype(int)
    lam_zip = pd.read_csv(LAM_ZIP_CSV).set_index("MODZCTA")[[str(l) for l in range(N_INTERVALS)]]
    lam_zip.columns = range(N_INTERVALS)
    bases = pd.read_csv(BASES_CSV)
    tp = pd.read_csv(TRUE_PTS_CSV, encoding="utf-8-sig")
    tp["MODZCTA"] = tp["label"].astype(str).str.split(",").str[0].astype(int)
    tp[["lon", "lat"]] = tp["modzcta"].str.split(expand=True).astype(float)
    od44 = read_od(OD44_CSV)

    print(f"[glm] {len(raw):,} dispatch records, {raw.zipcode.nunique()} ZIP code areas")
    ET, fits = fit_expected_T(raw, lam_zip.index)
    print(f"[glm] fitted {len(fits)} areas; imputed: {sorted(set(ET.index) - set(fits))}")

    # ---- check: 44 nodes, pi = 1, ArcGIS delta -> must equal the old gamma file
    g44 = pd.read_csv(GAMMA44_CSV)
    pi44 = pd.DataFrame({"node_id": ET.index, "zip": ET.index, "pi": 1.0})
    _, gn44, fl44, _ = node_gamma(ET, od44.reindex(ET.index).min(axis=1), pi44, lam_zip)
    old = g44.pivot_table(index="i", columns="l", values="gamma").reindex(index=ET.index)
    old_ET = g44.pivot_table(index="i", columns="l", values="expected_T").reindex(index=ET.index)
    print(f"[check] E[T] refit vs old file: max |diff| {np.abs(ET.values - old_ET.values).max():.2e} min")
    print(f"[check] 44-node gamma vs old file: max |diff| {np.abs(gn44.values - old.values).max():.2e} "
          f"(floor {fl44:.3f})")

    # ---- grid nodes
    nodes = pd.read_csv(NODES_CSV)
    share = pd.read_csv(SHARE_CSV)
    pi = share.rename(columns={"MODZCTA": "zip", "share_of_modzcta": "pi"})[["node_id", "zip", "pi"]]
    lam_grid = pd.read_csv(LAM_GRID_CSV).set_index("node_id")[[str(l) for l in range(N_INTERVALS)]]
    lam_grid.columns = range(N_INTERVALS)
    ids = nodes["node_id"].values

    if os.path.isfile(OD_CSV):
        D = read_od(OD_CSV, ids)
        D = D.reindex(columns=bases.CLUSTER_ID.values)
        assert not D.isna().any().any(), "ArcGIS OD matrix has gaps (check destination Name = node_id)"
        tag, src = "", "ArcGIS"
        E = straight_km(nodes["x"].values, nodes["y"].values, bases.XCoord.values, bases.YCoord.values)
        r = np.corrcoef(E.ravel(), D.to_numpy().ravel())[0, 1]
        E44 = straight_km(tp["lon"].values, tp["lat"].values, bases.XCoord.values, bases.YCoord.values)
        T44 = od44.reindex(index=tp["MODZCTA"].values, columns=bases.CLUSTER_ID.values).to_numpy()
        r44 = np.corrcoef(E44.ravel(), T44.ravel())[0, 1]
        print(f"[delta] corr with straight-line distance: {r:.3f} (existing 300x44 matrix: {r44:.3f}); "
              f"mean {D.to_numpy().mean():.2f} min (existing {T44.mean():.2f})")
        assert r > r44 - 0.1, "low correlation: OriginID is probably not CLUSTER_ID, or Name is not node_id"
    else:
        D = provisional_od(bases, nodes, tp, od44)
        tag, src = "_provisional", "PROVISIONAL straight-line curve"
        Dout = D.stack().rename("Total_TravelTime").reset_index()
        Dout.columns = ["dest", "OriginID", "Total_TravelTime"]
        Dout.insert(0, "Name", Dout["OriginID"].astype(str) + " - " + Dout["dest"].astype(str))
        Dout.drop(columns="dest").to_csv(
            os.path.join(GRID, f"Manhattan_ambulance_to_grid{CELL}m_traveltime{tag}.csv"), index=False)
    print(f"[delta] {D.shape[0]} nodes x {D.shape[1]} sites from {src}")

    dmin, jmin = D.min(axis=1), D.idxmin(axis=1)
    g_zip, g_node, floor, tilde = node_gamma(ET, dmin, pi, lam_zip)
    print(f"[gamma] floor = {floor:.3f} min (p5 of delta_min = {dmin.quantile(FLOOR_Q):.3f}); "
          f"{(dmin < floor).sum()} of {len(dmin)} nodes floored")

    # invariance check: sum_c lam gamma delta~ == sum_zip lam E[T]
    lhs = (lam_grid.loc[ids].values * g_node.loc[ids].values * tilde.loc[ids].values[:, None]).sum(0)
    rhs = (lam_zip.loc[ET.index].values * ET.values).sum(0)
    print(f"[check] per-interval sum lam*gamma*delta~ (grid) vs sum lam*E[T] (areas): "
          f"max rel diff {np.max(np.abs(lhs / rhs - 1)):.1e}")

    out = []
    for i in ids:
        for l in range(N_INTERVALS):
            g = g_node.at[i, l]
            out.append(("ems-only", i, int(jmin[i]) - 1, l, dmin[i], tilde[i],
                        g * tilde[i], g, g * tilde[i]))
    out = pd.DataFrame(out, columns=["response_type", "i", "j", "l", "delta_min_raw",
                                     "delta_min_for_gamma", "expected_T", "gamma",
                                     "dynamic_nearest_travel_time"])
    out.to_csv(os.path.join(GRID, f"gamma_grid{CELL}m{tag}.csv"), index=False)
    gz = g_zip.stack().rename("gamma").reset_index()
    gz.columns = ["MODZCTA", "l", "gamma"]
    gz.to_csv(os.path.join(GRID, f"gamma_zip_area_grid{CELL}m{tag}.csv"), index=False)

    # ---- bootstrap band of the node-average multiplier (same resampling as before)
    rng = np.random.default_rng(RNG_SEED)
    zones = list(fits)
    curves = np.zeros((B_BOOT, N_INTERVALS))
    ETb = {b: {} for b in range(B_BOOT)}
    for z in zones:
        K, h, lT = fits[z]
        n = len(h)
        for b in range(B_BOOT):
            idx = rng.integers(0, n, n)
            ETb[b][z] = _interval_expectation(_fit(h[idx], lT[idx], K), K)
    for b in range(B_BOOT):
        _, gb, _, _ = node_gamma(impute(pd.DataFrame(ETb[b]).T, ET.index), dmin, pi, lam_zip)
        curves[b] = gb.loc[ids].mean(axis=0).values
    avg = g_node.loc[ids].mean(axis=0).values
    band = pd.DataFrame({"l": range(N_INTERVALS), "gamma_mean": avg,
                         "lo95": np.percentile(curves, 2.5, axis=0),
                         "hi95": np.percentile(curves, 97.5, axis=0)})
    band.to_csv(os.path.join(GRID, f"gamma_band_grid{CELL}m{tag}.csv"), index=False)

    # ---- figure (same style as manhattan_gamma_step_plot.pdf)
    plt.rcParams.update({"font.size": 12, "font.family": "serif", "axes.labelsize": 14})
    xs = np.arange(N_INTERVALS + 1)
    old_avg = old.mean(axis=0).values
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.step(xs, np.append(avg, avg[-1]), where="post", color="#1f77b4", lw=2.5,
            label=f"{len(ids)} grid nodes")
    ax.fill_between(xs, np.append(band.lo95, band.lo95.iloc[-1]),
                    np.append(band.hi95, band.hi95.iloc[-1]), step="post",
                    alpha=0.25, color="#1f77b4", label="95% bootstrap band")
    ax.step(xs, np.append(old_avg, old_avg[-1]), where="post", color="0.4", lw=1.2,
            ls="--", label="44 ZIP code areas")
    ax.set_xlabel("Interval $l$ (30-minute)")
    ax.set_ylabel(r"Average Travel Time Multiplier ($\gamma$)")
    ax.set_xticks(np.arange(0, N_INTERVALS + 1, 4))
    ax.set_xlim(0, N_INTERVALS)
    ax.grid(True, ls=":", alpha=0.7)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(GRID, f"manhattan_gamma_step_plot_grid{CELL}m{tag}.pdf"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- summary
    lo, hi = int(np.argmin(avg)), int(np.argmax(avg))
    w = lam_grid.loc[ids].values
    print(f"[out] node-average gamma: min {avg[lo]:.2f} (l={lo}), max {avg[hi]:.2f} (l={hi}); "
          f"44-area curve: min {old_avg.min():.2f}, max {old_avg.max():.2f}")
    print(f"[out] delta_min over nodes: median {dmin.median():.2f}, mean {dmin.mean():.2f} min; "
          f"call-weighted expected nearest travel time "
          f"{(w * g_node.loc[ids].values * tilde.loc[ids].values[:, None]).sum() / w.sum():.2f} min")
    print(f"[out] -> {GRID}  (suffix '{tag}')")


if __name__ == "__main__":
    main()
