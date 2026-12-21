"""Draw daily city-wide demand with the model's forecast over the holdout period.

Usage:
    uv run python scripts/plot_holdout.py docs/holdout_forecast.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ACTUAL, FORECAST = "#9c9c9c", "#257de0"
REGION = "boulder_total"


def main(out_path: str, history_days: int = 120) -> None:
    training = pd.read_parquet("data/processed/training_frame.parquet")
    holdout = pd.read_parquet("artifacts/reports/holdout_predictions.parquet")
    actual = training[training["region"] == REGION].sort_values("ds")
    forecast = holdout[holdout["region"] == REGION].sort_values("ds")
    start = forecast["ds"].min() - pd.Timedelta(days=history_days)
    actual = actual[actual["ds"] >= start]

    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=200)
    ax.axvspan(forecast["ds"].min(), forecast["ds"].max(), color="#f5f5f5", linewidth=0)
    ax.plot(actual["ds"], actual["y"], color=ACTUAL, linewidth=1.2, label="Actual")
    ax.plot(forecast["ds"], forecast["yhat_final"], color=FORECAST, linewidth=2,
            label="Forecast")
    ax.text(forecast["ds"].min() + pd.Timedelta(days=2), 0.97, "Held-out 90 days",
            transform=ax.get_xaxis_transform(), va="top", color=MUTED, fontsize=8)
    ax.set_ylabel("kWh per day", color=MUTED, fontsize=8)
    ax.set_ylim(0, None)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(colors=MUTED, labelsize=7.5, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.legend(loc="lower left", ncols=2, frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title("Daily charging energy at Boulder's public chargers, actual vs forecast",
                 loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/holdout_forecast.png")
