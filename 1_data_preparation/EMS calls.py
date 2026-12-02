"""
Download the EMS dispatch records of Manhattan for 2024 from NYC Open Data
(EMS Incident Dispatch Data, dataset 76xm-jjuj) through the SODA3 query API and
save the filtered records as a Parquet file.

Set your own NYC Open Data app token before running the script, e.g. in PowerShell
    $env:SOCRATA_APP_TOKEN = "<your token>"
or in bash
    export SOCRATA_APP_TOKEN=<your token>

Filters (Section 6.1 and Supplement S3 of the paper):
  * borough Manhattan, incidents in 2024;
  * no transfers and no standby assignments;
  * valid dispatch and incident response times;
  * incident dispositions 82, 83, 91, 92, 93, 94, 95.
Calls with initial severity level <= 3 are classified as joint-response calls,
all other calls as EMS-only calls.
"""
import os
import time
import numpy as np
import pandas as pd
import requests

API_URL = "https://data.cityofnewyork.us/api/v3/views/76xm-jjuj/query.json"
APP_TOKEN = os.environ.get("SOCRATA_APP_TOKEN")
if not APP_TOKEN:
    raise SystemExit("Set the environment variable SOCRATA_APP_TOKEN to your NYC Open Data app token.")
PAGE_SIZE = 50000
SAVE_PATH = "manhattan_ems_filtered_2024.parquet"

# Field names must be lower case.
SELECT = """
    incident_id, incident_datetime, initial_call_type, initial_severity_level_code,
    first_assignment_datetime, dispatch_response_seconds_qy, first_activation_datetime,
    first_on_scene_datetime, incident_response_seconds_qy, incident_travel_tm_seconds_qy,
    first_to_hosp_datetime, first_hosp_arrival_datetime, borough, zipcode,
    incident_disposition_code
"""
WHERE = """
    incident_datetime >= '2024-01-01T00:00:00.000'
    AND incident_datetime < '2025-01-01T00:00:00.000'
    AND upper(borough) = 'MANHATTAN'
    AND (transfer_indicator = 'N' OR transfer_indicator IS NULL)
    AND (standby_indicator = 'N' OR standby_indicator IS NULL)
    AND valid_dispatch_rspns_time_indc = 'Y'
    AND valid_incident_rspns_time_indc = 'Y'
    AND incident_disposition_code IN ('82', '83', '91', '92', '93', '94', '95')
"""
QUERY = f"SELECT {SELECT} WHERE {WHERE} ORDER BY incident_datetime ASC"


def fetch_page(page_number):
    """One page of the SODA3 query (POST with the SoQL query and the page)."""
    body = {"query": QUERY,
            "page": {"pageNumber": page_number, "pageSize": PAGE_SIZE},
            "includeSynthetic": False}
    r = requests.post(API_URL, json=body, headers={"X-App-Token": APP_TOKEN}, timeout=600)
    r.raise_for_status()
    rows = r.json()
    if isinstance(rows, dict):          # some deployments wrap the rows
        rows = rows.get("data", rows.get("rows", []))
    return rows


records, page = [], 1
while True:
    rows = fetch_page(page)
    print(f"page {page}: {len(rows)} records")
    if not rows:
        break
    records.extend(rows)
    if len(rows) < PAGE_SIZE:
        break
    page += 1
    time.sleep(1)

df = pd.DataFrame.from_records(records)

time_cols = ["incident_datetime", "first_assignment_datetime", "first_activation_datetime",
             "first_on_scene_datetime", "first_to_hosp_datetime", "first_hosp_arrival_datetime"]
for col in time_cols:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col])

for col in ["dispatch_response_seconds_qy", "incident_response_seconds_qy", "incident_travel_tm_seconds_qy"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Severity levels 1-3: joint response; higher levels: EMS only.
df["initial_severity_level_code"] = pd.to_numeric(df["initial_severity_level_code"], errors="coerce")
df["initial_severity_category"] = np.where(df["initial_severity_level_code"] <= 3, "joint-response", "ems-only")

print(f"{len(df)} records saved to {SAVE_PATH}")
df.to_parquet(SAVE_PATH, index=False)
