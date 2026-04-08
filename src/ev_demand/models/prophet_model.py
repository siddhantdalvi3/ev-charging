from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from prophet import Prophet
from prophet.serialize import model_from_json, model_to_json


@dataclass
class RegionalProphetModel:
    region: str
    regressor_columns: list[str]
    model: Prophet | None = None

    def fit(self, frame: pd.DataFrame) -> "RegionalProphetModel":
        train = frame[["ds", "y", *self.regressor_columns]].copy()
        train = train.dropna(subset=["ds", "y", *self.regressor_columns])

        prophet = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode="additive",
        )
        for column in self.regressor_columns:
            prophet.add_regressor(column, standardize=True)

        prophet.fit(train)
        self.model = prophet
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.model is None:
            raise ValueError("Prophet model is not fitted.")

        features = frame[["ds", *self.regressor_columns]].copy()
        prediction = self.model.predict(features)
        return prediction[["ds", "yhat", "yhat_lower", "yhat_upper"]]


def save_prophet_model(model: RegionalProphetModel, output_path: Path) -> None:
    if model.model is None:
        raise ValueError("Cannot save an unfitted Prophet model.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(model_to_json(model.model), encoding="utf-8")


def load_prophet_model(
    region: str,
    regressor_columns: list[str],
    model_path: Path,
) -> RegionalProphetModel:
    serialized = model_path.read_text(encoding="utf-8")
    loaded = model_from_json(serialized)
    return RegionalProphetModel(region=region,
                                regressor_columns=regressor_columns,
                                model=loaded)
