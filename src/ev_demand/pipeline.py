from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import pandas as pd

from ev_demand.config import Settings
from ev_demand.data_sources.weather_ingest import fetch_weather_forecast
from ev_demand.evaluation.backtest import compute_metrics, evaluate_naive_weekly_baseline
from ev_demand.features.build_features import (
    add_calendar_features,
    build_training_frame,
    prophet_regressor_columns,
    residual_feature_columns,
)
from ev_demand.models.prophet_model import (
    RegionalProphetModel,
    load_prophet_model,
    save_prophet_model,
)
from ev_demand.models.residual_model import (
    ResidualCorrectionModel,
    load_residual_model,
    save_residual_model,
)


@dataclass
class RegionModelBundle:
    region: str
    regressor_columns: list[str]
    residual_feature_columns: list[str]
    prophet_model: RegionalProphetModel
    residual_model: ResidualCorrectionModel


def persist_training_frame(
    settings: Settings,
    demand_frame: pd.DataFrame,
    weather_frame: pd.DataFrame,
) -> pd.DataFrame:
    training_frame = build_training_frame(
        demand_frame=demand_frame,
        weather_frame=weather_frame,
        country=settings.target_country,
    )
    training_frame.to_parquet(settings.training_frame_path, index=False)
    return training_frame


def _region_slug(region: str) -> str:
    return region.replace(" ", "_").lower()


def _region_model_dir(settings: Settings, region: str) -> Path:
    return settings.model_dir / _region_slug(region)


def _save_region_models(settings: Settings, bundle: RegionModelBundle) -> None:
    region_dir = _region_model_dir(settings, bundle.region)
    region_dir.mkdir(parents=True, exist_ok=True)

    save_prophet_model(bundle.prophet_model, region_dir / "prophet.json")
    save_residual_model(bundle.residual_model, region_dir / "residual.pkl")

    metadata = {
        "region": bundle.region,
        "regressor_columns": bundle.regressor_columns,
        "residual_feature_columns": bundle.residual_feature_columns,
    }
    (region_dir / "metadata.json").write_text(json.dumps(metadata, indent=2),
                                              encoding="utf-8")


def _load_region_models(settings: Settings, region: str) -> RegionModelBundle:
    region_dir = _region_model_dir(settings, region)
    metadata_path = region_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Missing model metadata for region '{region}'.")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    regressor_cols = list(metadata["regressor_columns"])
    residual_cols = list(metadata["residual_feature_columns"])

    prophet_model = load_prophet_model(
        region=region,
        regressor_columns=regressor_cols,
        model_path=region_dir / "prophet.json",
    )
    residual_model = load_residual_model(region_dir / "residual.pkl")

    return RegionModelBundle(
        region=region,
        regressor_columns=regressor_cols,
        residual_feature_columns=residual_cols,
        prophet_model=prophet_model,
        residual_model=residual_model,
    )


def _available_model_regions(settings: Settings) -> list[str]:
    regions: list[str] = []
    for metadata_path in settings.model_dir.glob("*/metadata.json"):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        region = metadata.get("region")
        if isinstance(region, str):
            regions.append(region)
    return sorted(regions)


def train_and_evaluate(
        settings: Settings,
        holdout_days: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not settings.training_frame_path.exists():
        raise FileNotFoundError(
            "Training frame not found. "
            "Run pull-data first to build data/processed/training_frame.parquet."
        )

    training_frame = pd.read_parquet(settings.training_frame_path)
    training_frame["ds"] = pd.to_datetime(training_frame["ds"])

    regressor_cols = prophet_regressor_columns()
    residual_cols = residual_feature_columns(include_lag_features=False)

    metrics_rows: list[dict[str, float | str]] = []
    holdout_predictions: list[pd.DataFrame] = []

    for region, region_frame in training_frame.groupby("region"):
        region_frame = region_frame.sort_values("ds").reset_index(drop=True)

        min_required_points = holdout_days + 5
        if len(region_frame) < min_required_points:
            continue

        split_index = len(region_frame) - holdout_days
        train_df = region_frame.iloc[:split_index].copy()
        test_df = region_frame.iloc[split_index:].copy()

        train_df = train_df.dropna(
            subset=["y", *regressor_cols, *residual_cols])
        test_df = test_df.dropna(subset=["y", *regressor_cols, *residual_cols])
        if train_df.empty or test_df.empty:
            continue

        prophet_model = RegionalProphetModel(
            region=region, regressor_columns=regressor_cols).fit(train_df)

        train_pred = prophet_model.predict(train_df)
        train_eval = train_df.merge(train_pred[["ds", "yhat"]],
                                    on="ds",
                                    how="left")
        residual_target = train_eval["y"] - train_eval["yhat"]

        residual_model = ResidualCorrectionModel(
            feature_columns=residual_cols).fit(
                train_df,
                residual_target,
            )

        test_prophet_pred = prophet_model.predict(test_df)
        test_eval = test_df.merge(test_prophet_pred[["ds", "yhat"]],
                                  on="ds",
                                  how="left")

        residual_adjustment = residual_model.predict(test_df)
        test_eval["residual_adjustment"] = residual_adjustment.to_numpy()
        test_eval["yhat_final"] = (test_eval["yhat"] +
                                   test_eval["residual_adjustment"]).clip(
                                       lower=0)

        hybrid_metrics = compute_metrics(test_eval["y"],
                                         test_eval["yhat_final"])
        naive_metrics = evaluate_naive_weekly_baseline(
            region_frame, holdout_days=holdout_days)

        metrics_rows.append({
            "region": region,
            "model_mae": hybrid_metrics["mae"],
            "model_rmse": hybrid_metrics["rmse"],
            "model_smape": hybrid_metrics["smape"],
            "naive_mae": naive_metrics["mae"],
            "naive_rmse": naive_metrics["rmse"],
            "naive_smape": naive_metrics["smape"],
            "holdout_days": holdout_days,
        })

        holdout_predictions.append(test_eval[[
            "ds",
            "region",
            "y",
            "yhat",
            "residual_adjustment",
            "yhat_final",
        ]])

        _save_region_models(
            settings,
            RegionModelBundle(
                region=region,
                regressor_columns=regressor_cols,
                residual_feature_columns=residual_cols,
                prophet_model=prophet_model,
                residual_model=residual_model,
            ),
        )

    metrics_df = pd.DataFrame(metrics_rows)
    holdout_df = pd.concat(
        holdout_predictions,
        ignore_index=True) if holdout_predictions else pd.DataFrame()

    metrics_df.to_csv(settings.reports_dir / "train_metrics.csv", index=False)
    holdout_df.to_parquet(settings.reports_dir / "holdout_predictions.parquet",
                          index=False)

    return metrics_df, holdout_df


def predict_horizon(settings: Settings,
                    horizon_days: int | None = None) -> pd.DataFrame:
    horizon = horizon_days or settings.forecast_horizon_days

    if not settings.demand_raw_path.exists():
        raise FileNotFoundError(
            "Demand parquet missing. Run pull-data first so forecast start date can be inferred."
        )

    demand_frame = pd.read_parquet(settings.demand_raw_path)
    demand_frame["ds"] = pd.to_datetime(demand_frame["ds"])

    today = pd.Timestamp.today().normalize()
    max_ds = min(demand_frame["ds"].max(), today)
    forecast_start = (max_ds + timedelta(days=1)).date()
    forecast_end = (max_ds + timedelta(days=horizon)).date()

    weather_forecast = fetch_weather_forecast(
        settings=settings,
        start_date=forecast_start,
        end_date=forecast_end,
    )
    future_features = add_calendar_features(
        weather_forecast,
        country=settings.target_country,
    )

    weather_columns = ["temp_mean_c", "precip_mm", "wind_max_kmh"]
    calendar_columns = ["dow", "month", "day_of_year", "is_weekend", "is_holiday"]
    date_defaults = future_features.groupby("ds", as_index=False)[
        weather_columns + calendar_columns
    ].mean()

    # Only regions in the current demand data; models left over from an older
    # dataset would otherwise be forecast too.
    demand_regions = set(demand_frame["region"].astype(str))
    model_regions = [r for r in _available_model_regions(settings) if r in demand_regions]
    if not model_regions:
        raise FileNotFoundError(
            "No trained model artifacts found. Run train before predict."
        )

    outputs: list[pd.DataFrame] = []
    for region in model_regions:
        bundle = _load_region_models(settings, region)
        region_future = future_features[future_features["region"] == region].copy()
        if region_future.empty:
            region_future = date_defaults.copy()
            region_future["region"] = region

        prophet_pred = bundle.prophet_model.predict(region_future)
        residual_adj = bundle.residual_model.predict(region_future)

        region_output = region_future[["ds", "region"]].copy()
        region_output["yhat_prophet"] = prophet_pred["yhat"].to_numpy()
        region_output["yhat_residual_adjustment"] = residual_adj.to_numpy()
        region_output["yhat"] = (
            region_output["yhat_prophet"] +
            region_output["yhat_residual_adjustment"]).clip(lower=0)
        outputs.append(region_output)

    forecast = pd.concat(outputs, ignore_index=True)
    forecast = forecast.sort_values(["region", "ds"]).reset_index(drop=True)

    forecast.to_csv(settings.reports_dir / f"forecast_{horizon}d.csv",
                    index=False)
    forecast.to_parquet(settings.reports_dir / f"forecast_{horizon}d.parquet",
                        index=False)

    return forecast
