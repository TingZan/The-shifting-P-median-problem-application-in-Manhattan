# -*- coding: utf-8 -*-
"""
Swap the case-study data of this worktree to the 500 m grid demand nodes.

The ESTDH scripts locate their inputs by file name and align everything by
integer demand-node id, so the grid instance only needs the same files with
node_id in place of the ZIP code:

  demand_matrix_ems_only_hourly.csv            lambda_il   (MODZCTA := node_id)
  gamma_by_type_zipcode_hour.csv               gamma_il    (i := node_id)
  Manhattan_ambulance_to_demand_theoreticaldistance{,_nJ300}.csv
                                               delta_ij, ArcGIS Online OD
                                               (Name = "<site> - <node_id>")
  demand_matrix_ems_only_hourly_zoned.csv      node_id -> district (Field1, Zone),
                                               corrected zones (dominant by calls)
  availability_A2_plus60.csv                   A2 availability, 90 ambulances

Sources: demand_grid/ in the Box project folder (build_demand_grid.py,
build_grid_gamma.py, run_od_grid_arcgis.py).  The candidate sites and their
districts (Manhattan Ambulance Bases*.csv, Manhattan_Ambulance_Bases_Zoned.csv)
are unchanged.
"""
import os
import shutil
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BOX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "1_data_preparation")
GRID = os.path.join(BOX, "demand_grid")
L = 48
IVL = [str(l) for l in range(L)]

nodes = pd.read_csv(os.path.join(GRID, "demand_nodes_grid500m.csv"))
lam = pd.read_csv(os.path.join(GRID, "demand_matrix_grid500m.csv"))
assert (lam["node_id"].values == nodes["node_id"].values).all()

# 1. lambda
out = lam.rename(columns={"node_id": "MODZCTA"})[["MODZCTA", "coordinate", "x", "y"] + IVL]
out.to_csv(os.path.join(HERE, "demand_matrix_ems_only_hourly.csv"), index=False)

# 2. gamma (same schema as the 44-node file)
g = pd.read_csv(os.path.join(GRID, "gamma_grid500m.csv"))
assert set(g["i"]) == set(nodes["node_id"]) and g["l"].nunique() == L
g.to_csv(os.path.join(HERE, "gamma_by_type_zipcode_hour.csv"), index=False)

# 3. delta (with demand_zone, as in the nJ300 file)
od = pd.read_csv(os.path.join(GRID, "Manhattan_ambulance_to_grid500m_traveltime.csv"))
od["node"] = od["Name"].str.split(" - ").str[1].astype(int)
od["demand_zone"] = od["node"].map(nodes.set_index("node_id")["Zone"])
assert len(od) == 300 * len(nodes) and od["demand_zone"].notna().all()
od = od.drop(columns="node")
for f in ("Manhattan_ambulance_to_demand_theoreticaldistance.csv",
          "Manhattan_ambulance_to_demand_theoreticaldistance_nJ300.csv"):
    od.to_csv(os.path.join(HERE, f), index=False)

# 4. demand node -> district (the loader keeps rows whose Field1 is numeric)
pd.DataFrame({"Field1": nodes["node_id"], "Zone": nodes["Zone"]}).to_csv(
    os.path.join(HERE, "demand_matrix_ems_only_hourly_zoned.csv"), index=False)

# 5. availability A2
shutil.copy2(os.path.join(BOX, "availability_A2_plus60.csv"), HERE)
shutil.copy2(os.path.join(BOX, "availability_A2.csv"), HERE)
shutil.copy2(os.path.join(BOX, "generate_availability_A2.py"), HERE)

print(f"[grid] {len(nodes)} nodes, {lam[IVL].to_numpy().sum():.2f} calls/day, "
      f"{od.shape[0]} OD pairs, nodes per district "
      f"{nodes['Zone'].value_counts().sort_index().to_dict()}")
