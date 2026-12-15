"""Deterministic direct-return gradient boosting and safe feature alignment."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from src.baselines.models import split_fold

CONFIGS = {
    "xgboost": [
        {"max_depth": 2, "n_estimators": 100, "learning_rate": 0.03},
        {"max_depth": 3, "n_estimators": 150, "learning_rate": 0.03},
    ],
    "lightgbm": [
        {"max_depth": 2, "num_leaves": 4, "n_estimators": 100, "learning_rate": 0.03},
        {"max_depth": 3, "num_leaves": 8, "n_estimators": 150, "learning_rate": 0.03},
    ],
}


def estimator(family: str, config: dict, seed: int = 42):
    if family == "xgboost":
        return XGBRegressor(
            objective="reg:squarederror",
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=10.0,
            min_child_weight=10,
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
            **config,
        )
    if family == "lightgbm":
        return LGBMRegressor(
            objective="regression",
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=10.0,
            min_child_samples=40,
            random_state=seed,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
            **config,
        )
    raise ValueError("Unknown model family")


@dataclass
class ForecastModel:
    model: object
    features: list[str]
    metadata: dict

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if list(frame.columns) != self.features:
            raise ValueError("Predictor names and order must match the saved model")
        if np.isinf(frame.to_numpy(dtype=float)).any():
            raise ValueError("Infinite predictor value")
        result = np.asarray(self.model.predict(frame), dtype=float)
        if result.shape != (len(frame),) or not np.isfinite(result).all():
            raise ValueError("Invalid forecast shape or value")
        return result


def select_config(panel, ticker, horizon, features, family):
    """Equal-year MAE over three expanding inner folds; first candidate breaks ties."""
    losses = [[] for _ in CONFIGS[family]]
    for year in (2019, 2020, 2021):
        train, valid = split_fold(panel, ticker, horizon, year, features)
        for i, config in enumerate(CONFIGS[family]):
            model = estimator(family, config)
            model.fit(train[features], train[f"target_{horizon}"])
            estimate = model.predict(valid[features])
            losses[i].append(float(np.abs(valid[f"target_{horizon}"] - estimate).mean()))
    best = min(range(len(losses)), key=lambda i: (np.mean(losses[i]), i))
    return best, losses
