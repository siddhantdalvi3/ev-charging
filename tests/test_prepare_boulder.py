from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_boulder import daily_demand, in_long_zero_run, parse_start_times  # noqa: E402


def test_both_timestamp_formats_are_parsed() -> None:
    parsed = parse_start_times(pd.Series(["1/2/2018 8:52", "2023-06-02 05:23:17"]))
    assert parsed.tolist() == [pd.Timestamp("2018-01-02 08:52"),
                               pd.Timestamp("2023-06-02 05:23:17")]


def test_daily_demand_sums_per_day_and_fills_quiet_days() -> None:
    sessions = pd.DataFrame({
        "Start_Date___Time": ["1/1/2018 9:00", "1/1/2018 17:00", "1/3/2018 8:00"],
        "Address": ["1500 Pearl St", "900 Walnut St", "1500 Pearl St"],
        "Energy__kWh_": ["5.0", "2.5", "4.0"],
    })
    demand = daily_demand(sessions)
    total = demand[demand["region"] == "boulder_total"].set_index("ds")["demand_kwh"]
    pearl = demand[demand["region"] == "pearl_st"].set_index("ds")["demand_kwh"]
    assert total.tolist() == [7.5, 0.0, 4.0]
    assert pearl.tolist() == [5.0, 0.0, 4.0]


def test_daily_demand_stops_at_end_date():
    sessions = pd.DataFrame({
        "Start_Date___Time": ["08/31/2023 10:00", "09/01/2023 10:00"],
        "Address": ["1360 Gillaspie Dr", "1360 Gillaspie Dr"],
        "Energy__kWh_": [4.0, 6.0],
    })

    total = daily_demand(sessions).query("region == 'boulder_total'")
    assert total["ds"].max() == pd.Timestamp("2023-08-31")
    assert len(daily_demand(sessions, end_date=None).query("region == 'boulder_total'")) == 2


def test_long_zero_runs_are_marked_as_outages() -> None:
    series = pd.Series([3.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 2.0])
    marked = in_long_zero_run(series, min_days=4)
    assert marked.tolist() == [False, False, False, False, True, True, True, True, False]
