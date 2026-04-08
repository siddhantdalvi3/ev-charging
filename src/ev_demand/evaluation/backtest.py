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


def evaluate_naive_weekly_baseline(region_frame: pd.DataFrame,
                                   holdout_days: int) -> dict[str, float]:
    sorted_frame = region_frame.sort_values("ds").copy()
    sorted_frame["naive_pred"] = sorted_frame["y"].shift(7)

    test_frame = sorted_frame.tail(holdout_days).dropna(subset=["naive_pred"])
    if test_frame.empty:
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "smape": float("nan")
        }

    return compute_metrics(test_frame["y"], test_frame["naive_pred"])
