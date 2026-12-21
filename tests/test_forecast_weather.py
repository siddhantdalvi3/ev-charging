from __future__ import annotations

from datetime import date

import pandas as pd

from ev_demand.config import Settings
from ev_demand.data_sources import weather_ingest


def _fake_weather(start: date, days: int) -> pd.DataFrame:
    return pd.DataFrame({
        "ds": pd.date_range(start, periods=days, freq="D"),
        "temp_mean_c": 20.0,
        "precip_mm": 1.0,
        "wind_max_kmh": 10.0,
    })


def test_past_window_uses_archive_weather(monkeypatch) -> None:
    calls = []

    def fake_archive(**kwargs):
        calls.append(kwargs["endpoint"])
        return _fake_weather(kwargs["start_date"], 3)

    def fail_forecast(**kwargs):
        raise AssertionError("forecast endpoint should not be used for past dates")

    monkeypatch.setattr(weather_ingest, "_fetch_daily_weather", fake_archive)
    monkeypatch.setattr(weather_ingest, "_fetch_forecast_weather", fail_forecast)
    settings = Settings(region_coordinates={"a": (0.0, 0.0)})

    weather = weather_ingest.fetch_weather_forecast(settings, date(2023, 9, 1), date(2023, 9, 3))

    assert calls == [weather_ingest._ARCHIVE_URL]
    assert weather["temp_mean_c"].tolist() == [20.0, 20.0, 20.0]
