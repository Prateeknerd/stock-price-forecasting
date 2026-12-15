"""Small, reproducible, shared-configuration chronological Optuna studies."""

import time

import numpy as np
import optuna
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from src.baselines.models import split_fold

N_TRIALS = 20
SEED = 42
INNER_YEARS = (2019, 2020, 2021)
HORIZONS = (1, 5, 20)
SEARCH_SPACE = {
    "n_estimators": {"type": "int", "low": 60, "high": 180, "step": 20},
    "learning_rate": {"type": "float_log", "low": 0.01, "high": 0.08},
    "subsample": {"type": "float", "low": 0.7, "high": 1.0},
    "colsample_bytree": {"type": "float", "low": 0.7, "high": 1.0},
    "reg_alpha": {"type": "float", "low": 0.0, "high": 1.0},
    "reg_lambda": {"type": "float_log", "low": 0.1, "high": 20.0},
    "xgboost": {"max_depth": [2, 3], "min_child_weight": [5, 10, 15, 20]},
    "lightgbm": {
        "structure": {"d2_l4": [2, 4], "d3_l8": [3, 8]},
        "min_child_samples": [20, 30, 40, 50, 60, 70, 80],
    },
}
BASE_PARAMS = {
    "xgboost": {
        "max_depth": 2,
        "n_estimators": 100,
        "learning_rate": 0.03,
        "min_child_weight": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 10.0,
    },
    "lightgbm": {
        "structure": "d2_l4",
        "n_estimators": 100,
        "learning_rate": 0.03,
        "min_child_samples": 40,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 10.0,
    },
}


def suggest(trial, family):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 60, 180, step=20),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
    }
    if family == "xgboost":
        params["max_depth"] = trial.suggest_int("max_depth", 2, 3)
        params["min_child_weight"] = trial.suggest_int("min_child_weight", 5, 20, step=5)
    elif family == "lightgbm":
        params["structure"] = trial.suggest_categorical("structure", ["d2_l4", "d3_l8"])
        params["min_child_samples"] = trial.suggest_int("min_child_samples", 20, 80, step=10)
    else:
        raise ValueError("Unknown boosting family")
    return params


def estimator(family, params):
    settings = dict(params)
    if family == "xgboost":
        return XGBRegressor(
            objective="reg:squarederror",
            random_state=SEED,
            n_jobs=1,
            tree_method="hist",
            **settings,
        )
    if family == "lightgbm":
        structure = settings.pop("structure")
        shapes = {"d2_l4": (2, 4), "d3_l8": (3, 8)}
        if structure not in shapes:
            raise ValueError("Unknown tree structure")
        depth, leaves = shapes[structure]
        return LGBMRegressor(
            objective="regression",
            random_state=SEED,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
            subsample_freq=1,
            max_depth=depth,
            num_leaves=leaves,
            **settings,
        )
    raise ValueError("Unknown boosting family")


def inner_folds(panel, features):
    """Construct 18 equal-weight cells wholly inside the initial training period."""
    folds = []
    for ticker in sorted(panel.ticker.unique()):
        for horizon in HORIZONS:
            for year in INNER_YEARS:
                train, validation = split_fold(panel, ticker, horizon, year, features)
                if train[f"maturity_{horizon}"].max() >= validation.trading_date.min():
                    raise ValueError("Training target crossed inner forecast boundary")
                if validation[f"maturity_{horizon}"].max().year > 2021:
                    raise ValueError("Inner objective crossed initial training period")
                folds.append((ticker, horizon, year, train, validation))
    return folds


def evaluate(params, family, folds, features):
    """Return equal-cell mean absolute cumulative log-return error and cell values."""
    values = []
    for ticker, horizon, year, train, validation in folds:
        model = estimator(family, params)
        model.fit(train[features], train[f"target_{horizon}"])
        prediction = model.predict(validation[features])
        mae = float(np.abs(validation[f"target_{horizon}"] - prediction).mean())
        values.append({"ticker": ticker, "horizon": horizon, "year": year, "mae": mae})
    return float(np.mean([v["mae"] for v in values])), values


def objective(trial, family, folds, features):
    start = time.perf_counter()
    params = suggest(trial, family)
    score, cells = evaluate(params, family, folds, features)
    trial.set_user_attr("cells", cells)
    trial.set_user_attr("duration_seconds", time.perf_counter() - start)
    return score


def create_study(family, storage, study_name):
    if family not in BASE_PARAMS:
        raise ValueError("Unknown boosting family")
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=8),
        storage=storage,
        study_name=study_name,
    )
    study.enqueue_trial(BASE_PARAMS[family])
    return study
