from __future__ import annotations

import pandas as pd

from ev_demand.features.build_features import (
    build_training_frame,
    prophet_regressor_columns,
    residual_feature_columns,
)


def test_build_training_frame_adds_expected_columns() -> None:
    days = pd.date_range("2025-01-01", periods=12, freq="D")

    demand = pd.DataFrame({
        "ds": days,
        "region": ["berlin"] * len(days),
        "y": [100 + idx for idx in range(len(days))],
    })

    weather = pd.DataFrame({
        "ds": days,
        "region": ["berlin"] * len(days),
        "temp_mean_c": [5.0] * len(days),
        "precip_mm": [1.0] * len(days),
        "wind_max_kmh": [15.0] * len(days),
    })

    training = build_training_frame(demand, weather, country="DE")

    required = {
        "ds",
        "region",
        "y",
        "dow",
        "month",
        "day_of_year",
        "is_weekend",
        "is_holiday",
        "y_lag_1",
        "y_lag_7",
        "y_roll_7",
    }
    assert required.issubset(set(training.columns))


def test_feature_column_helpers_are_not_empty() -> None:
    assert len(prophet_regressor_columns()) > 0
    assert len(residual_feature_columns(include_lag_features=False)) > 0
    assert len(residual_feature_columns(include_lag_features=True)) > len(
        residual_feature_columns(include_lag_features=False))


def test_build_training_frame_handles_region_mismatch_weather() -> None:
    days = pd.date_range("2025-01-01", periods=10, freq="D")

    demand = pd.DataFrame({
        "ds": days,
        "region": ["north"] * len(days),
        "y": [200 + idx for idx in range(len(days))],
    })

    weather = pd.DataFrame({
        "ds": days,
        "region": ["berlin"] * len(days),
        "temp_mean_c": [7.0] * len(days),
        "precip_mm": [0.5] * len(days),
        "wind_max_kmh": [12.0] * len(days),
    })

    training = build_training_frame(demand, weather, country="DE")

    assert training[["temp_mean_c", "precip_mm",
                     "wind_max_kmh"]].isna().sum().sum() == 0
