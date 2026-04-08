from __future__ import annotations

import holidays
import pandas as pd


def add_calendar_features(frame: pd.DataFrame,
                          country: str = "DE") -> pd.DataFrame:
    enriched = frame.copy()
    enriched["ds"] = pd.to_datetime(enriched["ds"])

    enriched["dow"] = enriched["ds"].dt.dayofweek
    enriched["month"] = enriched["ds"].dt.month
    enriched["day_of_year"] = enriched["ds"].dt.dayofyear
    enriched["is_weekend"] = enriched["dow"].isin([5, 6]).astype(int)

    years = sorted(enriched["ds"].dt.year.unique().tolist())
    holiday_calendar = holidays.country_holidays(country, years=years)
    holiday_dates = set(holiday_calendar.keys())
    enriched["is_holiday"] = enriched["ds"].dt.date.isin(holiday_dates).astype(
        int)

    return enriched


def build_training_frame(
    demand_frame: pd.DataFrame,
    weather_frame: pd.DataFrame,
    country: str = "DE",
) -> pd.DataFrame:
    weather_columns = ["temp_mean_c", "precip_mm", "wind_max_kmh"]
    merged = demand_frame.merge(weather_frame, on=["ds", "region"], how="left")

    # If demand regions do not match weather regions, use date-level weather means.
    if merged[weather_columns].isna().all().all():
        date_weather = weather_frame.groupby(
            "ds", as_index=False)[weather_columns].mean()
        merged = merged.drop(columns=weather_columns).merge(date_weather,
                                                            on="ds",
                                                            how="left")

    # Region-wise fill keeps continuity when weather endpoint has sparse missing values.
    merged[weather_columns] = (
        merged.groupby("region")[weather_columns].ffill().bfill())

    # Final fallback keeps regressors usable even for sparse or mismatched sources.
    merged[weather_columns] = merged[weather_columns].fillna(
        merged[weather_columns].median())
    merged[weather_columns] = merged[weather_columns].fillna(0.0)

    merged = add_calendar_features(merged, country=country)

    merged = merged.sort_values(["region", "ds"]).reset_index(drop=True)
    merged["y_lag_1"] = merged.groupby("region")["y"].shift(1)
    merged["y_lag_7"] = merged.groupby("region")["y"].shift(7)
    merged["y_roll_7"] = (merged.groupby("region")["y"].shift(1).rolling(
        window=7, min_periods=3).mean().reset_index(0, drop=True))

    return merged


def prophet_regressor_columns() -> list[str]:
    return [
        "temp_mean_c",
        "precip_mm",
        "wind_max_kmh",
        "dow",
        "month",
        "is_weekend",
        "is_holiday",
    ]


def residual_feature_columns(include_lag_features: bool = False) -> list[str]:
    base_columns = [
        "temp_mean_c",
        "precip_mm",
        "wind_max_kmh",
        "dow",
        "month",
        "day_of_year",
        "is_weekend",
        "is_holiday",
    ]
    if include_lag_features:
        return base_columns + ["y_lag_1", "y_lag_7", "y_roll_7"]
    return base_columns
