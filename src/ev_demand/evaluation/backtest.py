from __future__ import annotations

import numpy as np
import pandas as pd


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    y_true_values = y_true.to_numpy(dtype=float)
    y_pred_values = y_pred.to_numpy(dtype=float)

    mae = float(np.mean(np.abs(y_true_values - y_pred_values)))
    rmse = float(np.sqrt(np.mean((y_true_values - y_pred_values)**2)))

    denominator = np.abs(y_true_values) + np.abs(y_pred_values)
    safe_denominator = np.where(denominator == 0, 1.0, denominator)
    smape = float(100.0 * np.mean(
        2.0 * np.abs(y_pred_values - y_true_values) / safe_denominator))

    return {
        "mae": mae,
        "rmse": rmse,
        "smape": smape,
    }


def naive_weekly_forecast(region_frame: pd.DataFrame, holdout_days: int) -> pd.Series:
    """Repeat the last week before the holdout across the whole holdout.

    This is what a seasonal naive forecast knows on the day it is made: it never
    sees actual values from inside the holdout window.
    """
    sorted_frame = region_frame.sort_values("ds")
    train_y = sorted_frame["y"].iloc[:-holdout_days].to_numpy()
    if len(train_y) < 7:
        return pd.Series(np.nan, index=sorted_frame.index[-holdout_days:])
    last_week = train_y[-7:]
    repeated = np.resize(last_week, holdout_days)
    return pd.Series(repeated, index=sorted_frame.index[-holdout_days:])


def evaluate_naive_weekly_baseline(region_frame: pd.DataFrame,
                                   holdout_days: int) -> dict[str, float]:
    sorted_frame = region_frame.sort_values("ds")
    test_frame = sorted_frame.tail(holdout_days)
    naive_pred = naive_weekly_forecast(sorted_frame, holdout_days)
    if naive_pred.isna().all():
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "smape": float("nan")
        }

    return compute_metrics(test_frame["y"], naive_pred)
