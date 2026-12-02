# -*- coding: utf-8 -*-
"""
Disaggregate MODZCTA-level EMS demand to a square grid (dasymetric split)
=========================================================================
The raw 2024 EMS records only carry a ZIP code, so the finest *observed*
spatial unit is the MODZCTA (44 in Manhattan). This script spreads each
MODZCTA's interval demand lambda_{z,l} over grid cells in proportion to an
ancillary weight measured at tax-lot level (NYC PLUTO), instead of evenly by
area, so parks / rail yards / piers receive no demand.

    lambda_{c,l} = sum_z  lambda_{z,l} * W(c ∩ z) / W(z)

W(.) = sum of the lot weight inside the piece. If a MODZCTA has zero total
weight, its demand falls back to an area split. Lot weight:

    w_lot = b_pop * resid_units_lot * (pop_z / resid_units_z)   (residents)
          + b_com * commercial_floor_area_lot                   (workers/visitors)

b_pop, b_com are fitted by non-negative least squares on the 44 MODZCTAs
(calls_z ~ b_pop*pop_z + b_com*com_z). Only their RATIO matters inside a ZIP;
ZIP totals are always the observed lambda_z.

NOTE on zones: demand_matrix_ems_only_hourly(_zoned).csv carry x/y coordinates
that are shifted by one row relative to MODZCTA (they follow the shapefile
order, in which 10026 sits at position 3). The ArcGIS zone join used those
shifted points, so the stored Zone is wrong for 17 of 44 ZIPs. This script
rebuilds ZIP -> Zone at the TRUE location and writes modzcta_zone_corrected.csv.
The ArcGIS distance matrix is NOT affected (it used the true points).

Grid: square cells rotated GRID_ANGLE degrees so cell edges follow the
Manhattan street grid; clipped to the 44 MODZCTA polygons; cells with zero
demand are dropped. Each node is located at the weight centroid of the lots
in its cell (not the geometric centre, which can fall in the river).

Outputs (folder demand_grid/):
  demand_matrix_grid{S}m.csv     node_id, coordinate, x, y, 0..47  (same layout
                                 as demand_matrix_ems_only_hourly.csv)
  demand_nodes_grid{S}m.csv      node metadata: dominant MODZCTA, Zone, shares
  cell_modzcta_share_grid{S}m.csv  cell x MODZCTA demand shares (for mapping
                                 gamma or any other ZIP-level parameter)
  demand_grid{S}m.geojson        cell polygons (WGS84) for ArcGIS
  weight_validation.csv          how well each proxy explains ZIP call volume
  aggregation_error.csv          call-weighted lot-to-node distance per scheme
                                 (each lot weighted by its allocated calls/day)
  modzcta_zone_corrected.csv     ZIP -> Zone at true location (vs stored)
  grid_maps.png

Data: PLUTO (NYC Open Data 64uk-42ks), MODZCTA shapefile, the project's
demand matrix and zone file. Requires geopandas.
"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely import affinity
from shapely.geometry import box
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)

DEMAND_CSV = os.path.join(HERE, "demand_matrix_ems_only_hourly.csv")
ZONED_CSV = os.path.join(HERE, "demand_matrix_ems_only_hourly_zoned.csv")
TRUE_PTS_CSV = os.path.join(HERE, "EMS Demand Call.csv")   # correct label/point pairs
BASES_ZONED_CSV = os.path.join(HERE, "Manhattan_Ambulance_Bases_Zoned.csv")
MODZCTA_SHP = os.path.join(
    PARENT, "Modified Zip Code Tabulation Areas (MODZCTA)_20260519",
    "geo_export_5fcf293d-e3c1-4016-ad4f-195ab71c614e.shp")
OUT_DIR = os.path.join(HERE, "demand_grid")
PLUTO_CSV = os.path.join(OUT_DIR, "pluto_manhattan.csv")
PLUTO_URL = ("https://data.cityofnewyork.us/resource/64uk-42ks.csv?"
             "$select=bbl,zipcode,latitude,longitude,bldgarea,resarea,comarea,"
             "officearea,retailarea,unitsres,unitstotal,landuse"
             "&$where=borough='MN'&$limit=100000")

CELL_SIZES = [1000, 500, 250]   # metres
GRID_ANGLE = 29.0               # Manhattan street grid, degrees east of north
WEIGHT = "w_lot"                # calibrated residents + commercial weight
CRS_M = "EPSG:32618"            # UTM 18N, metres

os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# 1. Inputs
# ----------------------------------------------------------------------
dem = pd.read_csv(DEMAND_CSV)
ivl = [c for c in dem.columns if c.isdigit()]
dem["MODZCTA"] = dem["MODZCTA"].astype(int)
lam = dem.set_index("MODZCTA")[ivl]

mz = gpd.read_file(MODZCTA_SHP)
mz["MODZCTA"] = pd.to_numeric(mz["modzcta"], errors="coerce")
mz = mz[mz["MODZCTA"].isin(lam.index)].to_crs(CRS_M)[["MODZCTA", "pop_est", "geometry"]]
assert len(mz) == len(lam), "MODZCTA polygons missing for some demand rows"

# --- ZIP -> Zone, repaired for the one-row coordinate shift ---------------
# The stored Zone of row r was computed at row r's (shifted) x/y. Find which
# MODZCTA polygon that point really lies in, and give THAT ZIP the zone.
zd = pd.read_csv(ZONED_CSV)
zd = zd[zd["Field1"].astype(str).str.isdigit()]
stored_zone = dict(zip(zd["Field1"].astype(int), zd["Zone"].astype(int)))
row_pts = gpd.GeoDataFrame(dem[["MODZCTA"]].rename(columns={"MODZCTA": "row_zip"}),
                           geometry=gpd.points_from_xy(dem.x, dem.y),
                           crs="EPSG:4326").to_crs(CRS_M)
hit = gpd.sjoin(row_pts, mz[["MODZCTA", "geometry"]], predicate="within")
zone_of = {int(z): stored_zone[int(r)] for r, z in zip(hit.row_zip, hit.MODZCTA)}
assert set(zone_of) == set(lam.index), "zone repair did not cover all ZIPs"
bz = pd.read_csv(BASES_ZONED_CSV, encoding="utf-8-sig")
bz = gpd.GeoDataFrame(bz, geometry=gpd.points_from_xy(bz.XCoord, bz.YCoord),
                      crs="EPSG:4326").to_crs(CRS_M)
bmaj = (gpd.sjoin(bz, mz[["MODZCTA", "geometry"]], predicate="within")
        .groupby("MODZCTA")["Zone"].agg(lambda s: s.value_counts().index[0]))
zfix = pd.DataFrame({"MODZCTA": sorted(zone_of)})
zfix["Zone_stored"] = zfix.MODZCTA.map(stored_zone)
zfix["Zone_corrected"] = zfix.MODZCTA.map(zone_of)
zfix["Zone_majority_of_bases_inside"] = zfix.MODZCTA.map(bmaj)
zfix.to_csv(os.path.join(OUT_DIR, "modzcta_zone_corrected.csv"), index=False)
has_b = zfix.Zone_majority_of_bases_inside.notna()
print(f"[zone] stored != corrected for {(zfix.Zone_stored != zfix.Zone_corrected).sum()}"
      f"/44 ZIPs; agreement with bases' own zones: stored "
      f"{(zfix.Zone_stored == zfix.Zone_majority_of_bases_inside)[has_b].sum()}/"
      f"{has_b.sum()}, corrected "
      f"{(zfix.Zone_corrected == zfix.Zone_majority_of_bases_inside)[has_b].sum()}/"
      f"{has_b.sum()}")

# true MODZCTA representative points (label/point pairs are correct here)
tp = pd.read_csv(TRUE_PTS_CSV, encoding="utf-8-sig")
tp["MODZCTA"] = tp["label"].astype(str).str.split(",").str[0].astype(int)
tp[["lon", "lat"]] = tp["modzcta"].str.split(expand=True).astype(float)

if not os.path.exists(PLUTO_CSV):
    pd.read_csv(PLUTO_URL).to_csv(PLUTO_CSV, index=False)
lots = pd.read_csv(PLUTO_CSV).dropna(subset=["latitude", "longitude"])
for c in ["bldgarea", "resarea", "comarea", "unitsres", "unitstotal"]:
    lots[c] = lots[c].fillna(0).clip(lower=0)
lots = gpd.GeoDataFrame(
    lots, geometry=gpd.points_from_xy(lots.longitude, lots.latitude),
    crs="EPSG:4326").to_crs(CRS_M)
lots = gpd.sjoin(lots, mz[["MODZCTA", "geometry"]], predicate="within",
                 how="inner").drop(columns="index_right")

# ----------------------------------------------------------------------
# 2. Calibrate the lot weight on ZIP-level call volume
#    calls_z = sum_k b_k * X_kz  (non-negative LS, no intercept)
# ----------------------------------------------------------------------
from scipy.optimize import nnls

calls = lam.sum(axis=1)                       # avg calls per day by MODZCTA
Z = pd.DataFrame(index=calls.index)
Z["pop"] = mz.set_index("MODZCTA")["pop_est"]
Z["units"] = lots.groupby("MODZCTA")["unitsres"].sum()
Z["com"] = lots.groupby("MODZCTA")["comarea"].sum()
Z["bldg"] = lots.groupby("MODZCTA")["bldgarea"].sum()
Z["km2"] = mz.set_index("MODZCTA").area / 1e6
Z = Z.fillna(0)


def fit(cols):
    A = Z[cols].values
    b, _ = nnls(A, calls.values)
    pred = A @ b
    r2 = 1 - ((calls.values - pred) ** 2).sum() / ((calls - calls.mean()) ** 2).sum()
    return b, r2


specs = {"land area (even split)": ["km2"],
         "total building floor area": ["bldg"],
         "residential units": ["units"],
         "population": ["pop"],
         "population + commercial floor area (USED)": ["pop", "com"]}
rows = []
for name, cols in specs.items():
    b, r2 = fit(cols)
    rows.append({"proxy": name, "R2": round(r2, 3),
                 "coefficients": "; ".join(f"{c}={v:.4g}" for c, v in zip(cols, b))})
val = pd.DataFrame(rows)
val.to_csv(os.path.join(OUT_DIR, "weight_validation.csv"), index=False)
print(val.to_string(index=False))

(b_pop, b_com), _ = fit(["pop", "com"])
ppl_per_unit = (Z["pop"] / Z["units"].where(Z["units"] > 0)).fillna(0)
lots["residents"] = lots["unitsres"] * lots["MODZCTA"].map(ppl_per_unit)
lots["w_lot"] = b_pop * lots["residents"] + b_com * lots["comarea"]
# calls/day allocated to each lot (used for the aggregation-error measure)
lots["lam_k"] = (lots["MODZCTA"].map(calls) * lots["w_lot"] /
                 lots.groupby("MODZCTA")["w_lot"].transform("sum"))
res_share = b_pop * Z["pop"].sum() / (b_pop * Z["pop"].sum() + b_com * Z["com"].sum())
print(f"[weight] b_pop={b_pop:.3e} calls/day/resident, b_com={b_com:.3e} "
      f"calls/day/sqft commercial -> {res_share:.0%} of demand attributed to residents")

# ----------------------------------------------------------------------
# 3. Grid + dasymetric split
# ----------------------------------------------------------------------
land = mz.union_all()
origin = land.centroid
land_rot = affinity.rotate(land, GRID_ANGLE, origin=origin)


def make_grid(size):
    minx, miny, maxx, maxy = land_rot.bounds
    xs = np.arange(minx, maxx + size, size)
    ys = np.arange(miny, maxy + size, size)
    cells = [box(x, y, x + size, y + size) for x in xs[:-1] for y in ys[:-1]]
    cells = [affinity.rotate(c, -GRID_ANGLE, origin=origin) for c in cells]
    g = gpd.GeoDataFrame({"cell": range(len(cells))}, geometry=cells, crs=CRS_M)
    return g[g.intersects(land)]


def weighted_dist(points, w, node_xy):
    """Demand-weighted mean Euclidean distance (m) from lots to their node."""
    d = np.hypot(points.x.values - node_xy[:, 0], points.y.values - node_xy[:, 1])
    return float((d * w).sum() / w.sum())


err_rows = []
# baseline: current 44 MODZCTA nodes at their (true) representative point
node_z = gpd.GeoDataFrame(
    tp[["MODZCTA"]], geometry=gpd.points_from_xy(tp.lon, tp.lat),
    crs="EPSG:4326").to_crs(CRS_M).set_index("MODZCTA")
xy = np.c_[node_z.loc[lots.MODZCTA].geometry.x, node_z.loc[lots.MODZCTA].geometry.y]
err_rows.append({"scheme": "MODZCTA (current, 44 nodes)", "n_nodes": len(dem),
                 "mean_lot_to_node_m": weighted_dist(lots.geometry, lots["lam_k"], xy)})

results = {}
for S in CELL_SIZES:
    grid = make_grid(S)
    pieces = gpd.overlay(grid, mz, how="intersection", keep_geom_type=True)
    pieces["piece"] = range(len(pieces))
    pieces["area"] = pieces.area
    lp = gpd.sjoin(lots[["MODZCTA", WEIGHT, "lam_k", "geometry"]],
                   pieces[["piece", "cell", "MODZCTA", "geometry"]],
                   predicate="within", how="inner", lsuffix="lot", rsuffix="pc")
    lp = lp[lp.MODZCTA_lot == lp.MODZCTA_pc]          # boundary safety
    pw = lp.groupby("piece")[WEIGHT].sum()
    pieces["w"] = pieces["piece"].map(pw).fillna(0)

    Wz = pieces.groupby("MODZCTA")["w"].transform("sum")
    Az = pieces.groupby("MODZCTA")["area"].transform("sum")
    pieces["share"] = np.where(Wz > 0, pieces.w / Wz.where(Wz > 0, 1), pieces.area / Az)
    assert np.allclose(pieces.groupby("MODZCTA")["share"].sum(), 1.0)

    P = pieces[["cell", "MODZCTA", "share"]].copy()
    lam_p = lam.loc[P.MODZCTA].values * P.share.values[:, None]
    lam_c = pd.DataFrame(lam_p, columns=ivl).groupby(P.cell.values).sum()
    lam_c = lam_c[lam_c.sum(axis=1) > 1e-9]
    assert np.isclose(lam_c.values.sum(), lam.values.sum())

    # node location = weight centroid of lots in the cell
    lp["wx"] = lp.geometry.x * lp[WEIGHT]
    lp["wy"] = lp.geometry.y * lp[WEIGHT]
    cw = lp.groupby("cell")[[WEIGHT, "wx", "wy"]].sum()
    g = grid.set_index("cell").loc[lam_c.index]
    land_part = g.intersection(land)
    nx = np.where(cw.reindex(lam_c.index)[WEIGHT] > 0,
                  (cw.wx / cw[WEIGHT]).reindex(lam_c.index),
                  land_part.representative_point().x)
    ny = np.where(cw.reindex(lam_c.index)[WEIGHT] > 0,
                  (cw.wy / cw[WEIGHT]).reindex(lam_c.index),
                  land_part.representative_point().y)
    nodes = gpd.GeoDataFrame(index=lam_c.index,
                             geometry=gpd.points_from_xy(nx, ny), crs=CRS_M)
    ll = nodes.to_crs("EPSG:4326")

    # cell x MODZCTA shares of the CELL's demand -> dominant ZIP and zone
    P["daily"] = lam_p.sum(axis=1)
    cz = P.groupby(["cell", "MODZCTA"])["daily"].sum().reset_index()
    cz = cz[cz.cell.isin(lam_c.index) & (cz.daily > 0)]
    cz["share_of_cell"] = cz.daily / cz.groupby("cell")["daily"].transform("sum")
    cz["share_of_modzcta"] = cz.daily / cz.MODZCTA.map(calls)
    dom = cz.sort_values("share_of_cell").groupby("cell").last()
    cz["Zone"] = cz.MODZCTA.map(zone_of)
    zshare = cz.groupby(["cell", "Zone"])["share_of_cell"].sum().reset_index()
    zdom = zshare.sort_values("share_of_cell").groupby("cell").last()

    node_id = pd.Series(range(len(lam_c)), index=lam_c.index)
    meta = pd.DataFrame({
        "node_id": node_id,
        "cell": lam_c.index,
        "x": ll.geometry.x.values, "y": ll.geometry.y.values,
        "land_km2": land_part.area.values / 1e6,
        "daily_calls": lam_c.sum(axis=1).values,
        "dominant_modzcta": dom.MODZCTA.reindex(lam_c.index).astype(int).values,
        "dominant_modzcta_share": dom.share_of_cell.reindex(lam_c.index).values,
        "n_modzcta": cz.groupby("cell").size().reindex(lam_c.index).values,
        "Zone": zdom.Zone.reindex(lam_c.index).astype(int).values,
        "zone_share": zdom.share_of_cell.reindex(lam_c.index).values,
    })
    mat = pd.concat([
        pd.DataFrame({"node_id": meta.node_id.values,
                      "coordinate": meta.x.astype(str).values + " " + meta.y.astype(str).values,
                      "x": meta.x.values, "y": meta.y.values}),
        lam_c.reset_index(drop=True).round(6)], axis=1)
    cz["node_id"] = cz.cell.map(node_id)

    tag = f"grid{S}m"
    mat.to_csv(os.path.join(OUT_DIR, f"demand_matrix_{tag}.csv"), index=False)
    meta.to_csv(os.path.join(OUT_DIR, f"demand_nodes_{tag}.csv"), index=False)
    cz[["node_id", "cell", "MODZCTA", "Zone", "daily", "share_of_cell",
        "share_of_modzcta"]].to_csv(
        os.path.join(OUT_DIR, f"cell_modzcta_share_{tag}.csv"), index=False)
    gj = gpd.GeoDataFrame(meta.drop(columns=["x", "y"]),
                          geometry=land_part.values, crs=CRS_M).to_crs("EPSG:4326")
    gj.to_file(os.path.join(OUT_DIR, f"demand_{tag}.geojson"), driver="GeoJSON")

    # aggregation error: each lot -> node of its cell
    lp_node = nodes.reindex(lp.cell)
    ok = lp_node.geometry.notna().values
    xy = np.c_[lp_node.geometry.x.values[ok], lp_node.geometry.y.values[ok]]
    err_rows.append({"scheme": f"{S} m grid", "n_nodes": len(lam_c),
                     "mean_lot_to_node_m": weighted_dist(
                         lp.geometry[ok], lp["lam_k"].values[ok], xy)})
    results[S] = (gj, meta)
    print(f"[{tag}] nodes={len(lam_c)}  cells split across >1 MODZCTA="
          f"{(meta.n_modzcta > 1).sum()}  cells split across zones="
          f"{(meta.zone_share < 0.999).sum()}")

err = pd.DataFrame(err_rows)
err.to_csv(os.path.join(OUT_DIR, "aggregation_error.csv"), index=False)
print(err.to_string(index=False))

# ----------------------------------------------------------------------
# 4. Maps
# ----------------------------------------------------------------------
mz_ll = mz.to_crs("EPSG:4326").reset_index(drop=True)
mz_ll["daily"] = mz_ll.MODZCTA.map(calls)
mz_ll["dens"] = mz_ll.daily / mz.area.values * 1e6
fig, axes = plt.subplots(1, 1 + len(CELL_SIZES), figsize=(4.2 * (1 + len(CELL_SIZES)), 9))
panels = [("ZIP code areas (44)", mz_ll, "dens")] + [
    (f"{S} m grid ({len(results[S][1])} nodes)",
     results[S][0].assign(dens=results[S][0].daily_calls / results[S][0].land_km2),
     "dens") for S in CELL_SIZES]
vmax = max(p[1][p[2]].quantile(0.98) for p in panels)
for ax, (title, gdf, col) in zip(axes, panels):
    gdf.plot(column=col, ax=ax, cmap="viridis", vmin=0, vmax=vmax,
             edgecolor="white", linewidth=0.2)
    mz_ll.boundary.plot(ax=ax, color="black", linewidth=0.3)
    ax.set_title(title, fontsize=11)
    ax.set_axis_off()
sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, vmax))
fig.colorbar(sm, ax=axes, shrink=0.5, label="avg daily EMS calls per km$^2$")
fig.savefig(os.path.join(OUT_DIR, "grid_maps.png"), dpi=200, bbox_inches="tight")
print("[out]", OUT_DIR)
