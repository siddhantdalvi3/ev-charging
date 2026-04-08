from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


@dataclass
class ResidualCorrectionModel:
    feature_columns: list[str]
    estimator: Pipeline | None = None

    def fit(self, frame: pd.DataFrame,
            residual_target: pd.Series) -> "ResidualCorrectionModel":
        design = frame[self.feature_columns].copy()

        estimator = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            (
                "gbm",
                HistGradientBoostingRegressor(
                    random_state=42,
                    learning_rate=0.05,
                    max_depth=5,
                    max_iter=300,
                ),
            ),
        ])
        estimator.fit(design, residual_target)
        self.estimator = estimator
        return self

    def predict(self, frame: pd.DataFrame) -> pd.Series:
        if self.estimator is None:
            raise ValueError("Residual model is not fitted.")

        design = frame[self.feature_columns].copy()
        values = self.estimator.predict(design)
        return pd.Series(values, index=frame.index, name="residual_adjustment")


def save_residual_model(model: ResidualCorrectionModel,
                        output_path: Path) -> None:
    if model.estimator is None:
        raise ValueError("Cannot save an unfitted residual model.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(model, handle)


def load_residual_model(model_path: Path) -> ResidualCorrectionModel:
    with model_path.open("rb") as handle:
        return pickle.load(handle)
