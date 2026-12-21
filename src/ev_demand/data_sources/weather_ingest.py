from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import requests

from ev_demand.config import Settings

_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_DAILY_VARIABLES = [
    "temperature_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
]


def _daily_payload_to_frame(daily: dict[str, list[object]]) -> pd.DataFrame:
    if not daily or "time" not in daily:
        return pd.DataFrame(
            columns=["ds", "temp_mean_c", "precip_mm", "wind_max_kmh"])

    return pd.DataFrame({
        "ds":
        pd.to_datetime(daily["time"]),
        "temp_mean_c":
        daily.get("temperature_2m_mean", [None] * len(daily["time"])),
        "precip_mm":
        daily.get("precipitation_sum", [None] * len(daily["time"])),
        "wind_max_kmh":
        daily.get("wind_speed_10m_max", [None] * len(daily["time"])),
    })


def _fetch_daily_weather(
    *,
    endpoint: str,
    latitude: float,
    longitude: float,
    start_date: date,
    end_date: date,
    timeout: int,
) -> pd.DataFrame:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": ",".join(_DAILY_VARIABLES),
        "timezone": "UTC",
    }

    response = requests.get(endpoint, params=params, timeout=timeout)
    response.raise_for_status()

    payload = response.json()
    daily = payload.get("daily") or {}

    return _daily_payload_to_frame(daily)


def _fetch_forecast_weather(
    *,
    latitude: float,
    longitude: float,
    forecast_days: int,
    timeout: int,
) -> pd.DataFrame:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": ",".join(_DAILY_VARIABLES),
        "timezone": "UTC",
        "forecast_days": forecast_days,
    }

    response = requests.get(_FORECAST_URL, params=params, timeout=timeout)
    response.raise_for_status()

    payload = response.json()
    daily = payload.get("daily") or {}

    return _daily_payload_to_frame(daily)


def ingest_weather_history(settings: Settings, start_date: date,
                           end_date: date) -> pd.DataFrame:
    """Fetch daily weather history for configured regions and persist to parquet."""

    capped_end_date = min(end_date, date.today())
    if start_date > capped_end_date:
        raise ValueError(
            "Weather history date window is invalid after capping to current date."
        )

    records: list[pd.DataFrame] = []
    for region, (lat, lon) in settings.region_coordinates.items():
        weather = _fetch_daily_weather(
            endpoint=_ARCHIVE_URL,
            latitude=lat,
            longitude=lon,
            start_date=start_date,
            end_date=capped_end_date,
            timeout=settings.weather_timeout_seconds,
        )
        weather["region"] = region
        records.append(weather)

    combined = pd.concat(records, ignore_index=True)
    combined = combined[[
        "ds", "region", "temp_mean_c", "precip_mm", "wind_max_kmh"
    ]]
    combined = combined.sort_values(["region", "ds"]).reset_index(drop=True)

    combined.to_parquet(settings.weather_raw_path, index=False)
    return combined


def fetch_weather_forecast(settings: Settings, start_date: date,
                           end_date: date) -> pd.DataFrame:
    """Fetch daily weather forecast for configured regions."""

    # Open-Meteo free forecast endpoint supports up to 16 days.
    forecast_days = max(1, min(16, (end_date - start_date).days + 1))
    # A window that has already passed (data that ends in the past) uses observed
    # weather from the archive, since the forecast endpoint only covers recent days.
    window_in_past = end_date < date.today() - timedelta(days=7)

    records: list[pd.DataFrame] = []
    for region, (lat, lon) in settings.region_coordinates.items():
        if window_in_past:
            weather = _fetch_daily_weather(
                endpoint=_ARCHIVE_URL,
                latitude=lat,
                longitude=lon,
                start_date=start_date,
                end_date=end_date,
                timeout=settings.weather_timeout_seconds,
            )
        else:
            weather = _fetch_forecast_weather(
                latitude=lat,
                longitude=lon,
                forecast_days=forecast_days,
                timeout=settings.weather_timeout_seconds,
            )
        weather["region"] = region
        records.append(weather)

    combined = pd.concat(records, ignore_index=True)
    combined = combined[[
        "ds", "region", "temp_mean_c", "precip_mm", "wind_max_kmh"
    ]]
    combined = combined[(combined["ds"].dt.date >= start_date)
                        & (combined["ds"].dt.date <= end_date)]

    full_dates = pd.date_range(start_date, end_date, freq="D")
    completed: list[pd.DataFrame] = []
    for region in settings.region_coordinates:
        template = pd.DataFrame({"ds": full_dates, "region": region})
        region_weather = combined[combined["region"] == region]
        region_filled = template.merge(region_weather,
                                       on=["ds", "region"],
                                       how="left")
        weather_cols = ["temp_mean_c", "precip_mm", "wind_max_kmh"]
        region_filled[weather_cols] = region_filled[weather_cols].ffill(
        ).bfill()
        completed.append(region_filled)

    combined = pd.concat(completed, ignore_index=True)
    weather_cols = ["temp_mean_c", "precip_mm", "wind_max_kmh"]
    combined[weather_cols] = combined[weather_cols].fillna(
        combined[weather_cols].median())
    combined[weather_cols] = combined[weather_cols].fillna(0.0)
    combined = combined.sort_values(["region", "ds"]).reset_index(drop=True)

    return combined
