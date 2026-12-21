from __future__ import annotations

import numpy as np
import pandas as pd

from ev_demand.evaluation.backtest import naive_weekly_forecast
from ev_demand.features.build_features import build_training_frame


def _weather(days: pd.DatetimeIndex, region: str) -> pd.DataFrame:
    return pd.DataFrame({"ds": days, "region": region, "temp_mean_c": 5.0,
                         "precip_mm": 0.0, "wind_max_kmh": 10.0})


def test_rolling_mean_does_not_cross_regions() -> None:
    days = pd.date_range("2025-01-01", periods=10, freq="D")
    demand = pd.concat([
        pd.DataFrame({"ds": days, "region": "a", "y": 1000.0}),
        pd.DataFrame({"ds": days, "region": "b", "y": 1.0}),
    ])
    weather = pd.concat([_weather(days, "a"), _weather(days, "b")])
    frame = build_training_frame(demand, weather, country="US")
    b = frame[frame["region"] == "b"]
    # Region b's first days have no history of its own, and must not borrow a's.
    assert b["y_roll_7"].iloc[:3].isna().all()
    assert np.allclose(b["y_roll_7"].dropna(), 1.0)


def test_naive_forecast_never_sees_the_holdout() -> None:
    days = pd.date_range("2025-01-01", periods=21, freq="D")
    y = list(range(14)) + [999] * 7
    frame = pd.DataFrame({"ds": days, "y": y})
    forecast = naive_weekly_forecast(frame, holdout_days=10)
    # The last training week is days 4..10 (values 4..10), repeated.
    assert forecast.tolist() == [4, 5, 6, 7, 8, 9, 10, 4, 5, 6]
