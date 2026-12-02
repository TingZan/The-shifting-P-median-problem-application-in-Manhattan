# The shifting p-median problem: code, data, and results

This repository contains the code, the processed data, and the result files for the paper
*The shifting p-median problem: An application to emergency medical services*
(T. Cona, R. Batta, N. Simpson). It covers the data preparation, the computational experiments
with 44 demand nodes (Section 6 of the paper), and the Manhattan case study with 246 demand nodes
on a 500 m grid (Section 7 and Appendix B).

## Folders

| Folder | Paper | Content |
|---|---|---|
| `1_data_preparation/` | Section 6.1, Supplement S3 and S5 | Download and filtering of the EMS dispatch records, demand nodes of the 500 m grid, travel-time multipliers, origin-destination travel times |
| `2_factorial_44nodes/` | Sections 4.2 and 6 | MILP, ESTDH-T, ESTDH-S, ESTDH-TS on the 44 ZIP code areas; 3^3 factorial design; LP relaxations of the two relocation formulations |
| `3_case_study_grid500m/` | Section 7, Appendix B | Case study with 246 grid nodes and P = 30, 60, 90 ambulances; static benchmark and local search; lower bound for every relocation budget; analysis of the full-availability results |

The folders `2_factorial_44nodes/` and `3_case_study_grid500m/` are self-contained: each holds the
solver code and the input files of its instance. Several input files have the same name in both
folders but different content (44 versus 246 demand nodes), so the scripts must be run from inside
their own folder.

## Requirements

- Python 3.12 and the packages in `requirements.txt`
- Gurobi 12.0.1 with a valid license (academic licenses are free)
- For `1_data_preparation/run_od_grid_arcgis.py` only: ArcGIS Pro with an ArcGIS Online account;
  the origin-destination solve uses ArcGIS Online credits

## Data

| File(s) | Source |
|---|---|
| `demand_matrix_ems_only_hourly.csv`, `glm_raw_travel_times.csv`, `EMS Demand Call.csv` | Derived from the NYC Open Data *EMS Incident Dispatch Data*, 2024 |
| `Manhattan Ambulance Bases*.csv` | Candidate sites (CSLs): k-means centroids of the street intersections of the TIGER/Line road network |
| `Manhattan_ambulance_to_*` (not included) | Free-flow travel times from the ArcGIS Online routing service ("Driving Time" travel mode, no departure time); see below |
| `gamma_by_type_zipcode_hour.csv` | Travel-time multipliers estimated by the generalized linear model of Section 6.1 / Supplement S5 |
| `1_data_preparation/demand_grid/` | Grid cells, call shares of the cells (from NYC PLUTO tax lots), demand matrices of the 250 m, 500 m, and 1,000 m grids |
| `availability_A2*.csv` | Prescribed availability scenarios of the case study (`generate_availability_A2.py`, seed 2026) |

**Travel times.** The free-flow travel times between the candidate sites and the demand nodes were
computed with the ArcGIS Online routing service, whose terms of use restrict the redistribution of
data derived from Esri street data. The matrices (`Manhattan_ambulance_to_demand_theoreticaldistance*.csv`
in `2_factorial_44nodes/` and `3_case_study_grid500m/`, and
`1_data_preparation/demand_grid/Manhattan_ambulance_to_grid500m_traveltime.csv`) are therefore not
included. They can be recomputed with `1_data_preparation/run_od_grid_arcgis.py`, which requires
ArcGIS Pro and an ArcGIS Online account, and they are available from the authors on request for
the verification of the results. Place them in the folders listed above before running the
experiments. All other result files, including the plans of every run, are included.

`1_data_preparation/EMS calls.py` downloads the dispatch records through the SODA3 query API of
NYC Open Data (`https://data.cityofnewyork.us/api/v3/views/76xm-jjuj/query.json`), which requires an
app token. Set your own NYC Open Data app token in the environment variable `SOCRATA_APP_TOKEN`
before running it.

## Reproducing the results

All commands are run from inside the respective folder.

**Section 6 (44 nodes).**
`ESTDH_factorial_three_methods.py` solves the 27 runs with the three heuristics, and
`run_factorial_windows.sh` / `run_milp_windows.sh` start several workers on one machine. Each run
writes its plan and summaries to `39 Factorial full availability penalty=0.1/`.
`factorial_effects.py` reproduces the decomposition of the variation in Section 6.3 from
`factorial_expected.csv`, and `factorial_interaction_figure.py` the interaction figure of the
supplement. `lp_tight.py` compares the LP relaxations of the two relocation formulations (Section 4.2).

**Section 7 (grid case study).**

```
python case_study_grid.py check               # district availability check
python case_study_grid.py worker --threads 4  # one worker; start several to share the runs
python case_study_grid.py collect             # summaries of all runs
bash ils_chain.sh                             # local search for the static benchmark, then the analysis
python case_study_grid_analysis.py            # tables, figures, and numbers of Section 7
python dynamic_lower_bound.py out.csv         # lower bound for every relocation budget
python full_availability_weight_analysis.py   # spatial pattern of demand (Section 7.4)
python demand_variation_bound.py out.csv      # bounds of the proposition on the value of following demand
```

The results of all runs are stored in `41 Case study grid500m qp=300/`; the tables and figures of
the paper are in its `analysis/` subfolder. Solve times depend on the machine and on the number of
runs solved in parallel.

## Result files

Only the files needed to rebuild the tables and figures are included: the plans of all runs
(`estdh_ambulance_trajectory.csv`, `estdh_relocation_ledger.csv`), their summaries, and the analysis
outputs. Solver logs, model files, and the assignments of the demand nodes, which follow from the
plans by nearest-available dispatch, are omitted.

## License

The code is released under the MIT License (see `LICENSE`). The input data derived from third-party
sources (NYC Open Data, U.S. Census TIGER/Line, NYC PLUTO) remain subject to the terms of their
providers.
