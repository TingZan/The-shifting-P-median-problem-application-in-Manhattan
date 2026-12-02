# -*- coding: utf-8 -*-
"""
OD cost matrix: 300 candidate sites x grid demand nodes, ArcGIS Online.
Run with ArcGIS Pro's Python (arcgispro-py3), signed in to arcgis.com:

  "C:\\Program Files\\ArcGIS\\Pro\\bin\\Python\\envs\\arcgispro-py3\\python.exe" run_od_grid_arcgis.py 500

Reproduces the settings of the solve that produced
Manhattan_ambulance_to_demand_theoreticaldistance.csv (layer "OD Cost Matrix 2"
in MyProject.aprx): ArcGIS Online routing service, travel mode copied from
that layer ("Driving Time", no time of day), same 300 origin features
(OID k = CLUSTER_ID k).  Five ZIP code points are added as check
destinations and compared with the existing matrix.

Uses ArcGIS Online credits (one per-pair charge for every origin x destination).
"""
import csv
import os
import sys
import arcpy

CELL = int(sys.argv[1]) if len(sys.argv) > 1 else 500
HERE = os.path.dirname(os.path.abspath(__file__))
APRX = os.environ.get("SPMP_APRX", r"path\to\your\ArcGIS\project.aprx")  # project with the reference OD layer
REF_LAYER = "OD Cost Matrix 2"
ORIGINS = os.environ.get("SPMP_OD_ORIGINS", r"path\to\the\300\candidate\sites\feature\class")  # was: ...\ODCostMatrixSolver5ikkk\Originsp0yo"
NODES_CSV = os.path.join(HERE, "demand_grid", f"demand_nodes_grid{CELL}m.csv")
ZIP_PTS_CSV = os.path.join(HERE, "EMS Demand Call.csv")
OLD_OD_CSV = os.path.join(HERE, "Manhattan_ambulance_to_demand_theoreticaldistance.csv")
OUT_CSV = os.path.join(HERE, "demand_grid", f"Manhattan_ambulance_to_grid{CELL}m_traveltime.csv")
CHECK_ZIPS = [10001, 10009, 10025, 10036, 10128]
WORK = os.path.join(os.environ.get("TEMP", HERE), "spmp_od_work")

arcpy.env.overwriteOutput = True
os.makedirs(WORK, exist_ok=True)
gdb = os.path.join(WORK, "od_work.gdb")
if not arcpy.Exists(gdb):
    arcpy.management.CreateFileGDB(WORK, "od_work.gdb")

# ---- travel mode copied from the layer that produced the 300 x 44 matrix
aprx = arcpy.mp.ArcGISProject(APRX)
ref = [l for l in aprx.listMaps("Map")[0].listLayers()
       if l.isNetworkAnalystLayer and l.name == REF_LAYER][0]
tm = arcpy.na.GetSolverProperties(ref).travelMode
print(f"[od] travel mode '{tm.name}' from layer '{REF_LAYER}', portal {arcpy.GetActivePortalURL()}")

# ---- destinations: grid nodes (Name = node_id) + check ZIP points (Name = Z<zip>)
sr = arcpy.SpatialReference(4326)
dest = arcpy.management.CreateFeatureclass(gdb, "dest", "POINT", spatial_reference=sr)[0]
arcpy.management.AddField(dest, "Name", "TEXT", field_length=20)
n_nodes = 0
with arcpy.da.InsertCursor(dest, ["SHAPE@XY", "Name"]) as cur:
    with open(NODES_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            cur.insertRow(((float(r["x"]), float(r["y"])), str(int(r["node_id"]))))
            n_nodes += 1
    with open(ZIP_PTS_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            z = int(r["label"].split(",")[0])
            if z in CHECK_ZIPS:
                lon, lat = map(float, r["modzcta"].split())
                cur.insertRow(((lon, lat), f"Z{z}"))
print(f"[od] destinations: {n_nodes} nodes + {len(CHECK_ZIPS)} check ZIP points")

# ---- solve
layer = arcpy.na.MakeODCostMatrixAnalysisLayer(
    "https://www.arcgis.com/", "OD_grid", tm, line_shape="STRAIGHT_LINES").getOutput(0)
sub = arcpy.na.GetNAClassNames(layer)
arcpy.na.AddLocations(layer, sub["Origins"], ORIGINS, "Name Name #", append="CLEAR")
arcpy.na.AddLocations(layer, sub["Destinations"], dest, "Name Name #", append="CLEAR")
print("[od] solving (ArcGIS Online) ...")
res = arcpy.na.Solve(layer, ignore_invalids="SKIP", terminate_on_solve_error="TERMINATE")
print(res.getMessages(1))

lines = layer.listLayers(sub["ODLines"])[0]
flds = ["Name", "OriginID", "DestinationID", "DestinationRank", "Total_TravelTime", "Total_Kilometers"]
rows = [r for r in arcpy.da.SearchCursor(lines, flds)]
print(f"[od] {len(rows)} OD lines returned")

# ---- check against the existing matrix
old = {}
with open(OLD_OD_CSV, encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        old[(int(r["OriginID"]), int(r["Name"].split(" - ")[1]))] = float(r["Total_TravelTime"])
diffs = [abs(t - old[(o, int(n.split(" - ")[1][1:]))])
         for n, o, d, k, t, km in rows if n.split(" - ")[1].startswith("Z")]
if diffs:
    diffs.sort()
    print(f"[check] {len(diffs)} site-ZIP pairs vs existing matrix: "
          f"max |diff| {diffs[-1]:.4f} min, median {diffs[len(diffs)//2]:.4f} min")

# ---- write nodes only, same columns as the existing file
node_rows = [r for r in rows if not r[0].split(" - ")[1].startswith("Z")]
with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(flds)
    w.writerows(node_rows)
print(f"[out] {len(node_rows)} rows -> {OUT_CSV}")
