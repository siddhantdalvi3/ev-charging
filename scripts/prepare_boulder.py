"""Build daily charging demand from the City of Boulder's public charging sessions.

Source: City of Boulder Open Data, "Electric Vehicle Charging Station Data" (CC0),
one row per charging session at city-owned public chargers since January 2018.

Usage:
    uv run python scripts/prepare_boulder.py --output data/raw/boulder_daily_demand.csv
    uv run python scripts/prepare_boulder.py --sessions-csv sessions.csv --output ...
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

SERVICE = ("https://services.arcgis.com/ePKBjXrBZ2vEEgWd/arcgis/rest/services/"
           "Electric_Vehicle_Charging_Station_Data/FeatureServer/0/query")
PAGE_SIZE = 1000

# The four sites with sessions from 2018 through the end of the data.
SITES = {
    "1360 Gillaspie Dr": "gillaspie",
    "3172 Broadway": "north_broadway",
    "1500 Pearl St": "pearl_st",
    "1100 Spruce St": "spruce_st",
}

# From September 2023 the number of sessions halves at every site at once, while
# the number of reporting stations rises. The cause is not documented, so the
# series stops before that break by default.
END_DATE = "2023-08-31"

# A site with no sessions for this many days in a row was closed or out of
# service (for example spring 2020, or Spruce St in the second half of 2022).
# Those days are left out instead of being counted as zero demand.
OUTAGE_DAYS = 14


def download_sessions(session: requests.Session | None = None) -> pd.DataFrame:
    """Fetch every session from the city's ArcGIS feature service."""
    http = session or requests.Session()
    count = http.get(SERVICE, params={"where": "1=1", "returnCountOnly": "true", "f": "json"},
                     timeout=60).json()["count"]

    def page(offset: int) -> list[dict]:
        params = {"where": "1=1", "outFields": "*", "orderByFields": "ObjectId2",
                  "resultOffset": offset, "resultRecordCount": PAGE_SIZE, "f": "json"}
        response = http.get(SERVICE, params=params, timeout=60)
        response.raise_for_status()
        return [feature["attributes"] for feature in response.json()["features"]]

    with ThreadPoolExecutor(max_workers=6) as pool:
        pages = list(pool.map(page, range(0, count, PAGE_SIZE)))
    return pd.DataFrame([row for rows in pages for row in rows])


def parse_start_times(values: pd.Series) -> pd.Series:
    """Parse local start times, which come in two formats in the source."""
    us_format = pd.to_datetime(values, format="%m/%d/%Y %H:%M", errors="coerce")
    iso_format = pd.to_datetime(values, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    return us_format.fillna(iso_format)


def daily_demand(sessions: pd.DataFrame, end_date: str | None = END_DATE) -> pd.DataFrame:
    """Sum energy per local day, for the whole city and for each site in SITES."""
    frame = pd.DataFrame({
        "ds": parse_start_times(sessions["Start_Date___Time"]).dt.normalize(),
        "address": sessions["Address"].str.strip(),
        "demand_kwh": pd.to_numeric(sessions["Energy__kWh_"], errors="coerce"),
    }).dropna(subset=["ds", "demand_kwh"])
    if end_date is not None:
        frame = frame[frame["ds"] <= pd.Timestamp(end_date)]

    parts = [frame.assign(region="boulder_total")]
    parts += [frame[frame["address"] == address].assign(region=region)
              for address, region in SITES.items()]
    combined = pd.concat(parts, ignore_index=True)

    daily = combined.groupby(["region", "ds"], as_index=False)["demand_kwh"].sum()
    # A day without sessions is zero demand, unless it is part of a long outage.
    filled = []
    for region, group in daily.groupby("region"):
        days = pd.date_range(group["ds"].min(), group["ds"].max(), freq="D")
        series = group.set_index("ds")["demand_kwh"].reindex(days, fill_value=0.0)
        series = series[~in_long_zero_run(series, OUTAGE_DAYS)]
        filled.append(pd.DataFrame({"ds": series.index, "region": region,
                                    "demand_kwh": series.to_numpy()}))
    return pd.concat(filled, ignore_index=True)


def in_long_zero_run(series: pd.Series, min_days: int) -> pd.Series:
    """Mark values that belong to a run of at least min_days zeros in a row."""
    is_zero = series.eq(0)
    run_id = is_zero.ne(is_zero.shift()).cumsum()
    run_length = is_zero.groupby(run_id).transform("size")
    return is_zero & (run_length >= min_days)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sessions-csv", type=Path, default=None,
                        help="Use a saved sessions CSV instead of downloading.")
    parser.add_argument("--save-sessions", type=Path, default=None,
                        help="Also save the downloaded sessions here.")
    parser.add_argument("--end-date", default=END_DATE,
                        help="Last day to keep (YYYY-MM-DD); 'none' keeps everything.")
    parser.add_argument("--output", type=Path, default=Path("data/raw/boulder_daily_demand.csv"))
    args = parser.parse_args()

    if args.sessions_csv:
        sessions = pd.read_csv(args.sessions_csv)
    else:
        sessions = download_sessions()
        if args.save_sessions:
            args.save_sessions.parent.mkdir(parents=True, exist_ok=True)
            sessions.to_csv(args.save_sessions, index=False)

    end_date = None if args.end_date.lower() == "none" else args.end_date
    demand = daily_demand(sessions, end_date=end_date)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    demand.to_csv(args.output, index=False)
    summary = demand.groupby("region").agg(first=("ds", "min"), last=("ds", "max"),
                                           days=("ds", "size"), kwh=("demand_kwh", "sum"))
    print(f"{len(sessions):,} sessions -> {args.output}")
    print(summary.round({"kwh": 0}).to_string())


if __name__ == "__main__":
    main()
