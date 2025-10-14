import time
import warnings
from pathlib import Path
from typing import Union

import pandas as pd
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from tabadapt.shared.helpers import seconds_to_string
from tabadapt.shared.result import Result


def train_predictor(predictor, x_train, y_train, x_test, y_test) -> float:
    """Train one of the MLE predictors. If we are working with the TabNet model some
    additional data transformations need to be applied for the model to work.

    We use the mean squared error (MSE) as performance metric.

    :param predictor: the model to train
    :param x_train: train data excluding the target
    :param y_train: target of train data
    :param x_test: test data excluding the target
    :param y_test: target of test data
    :return: the calculated MSE
    """
    if isinstance(predictor, TabNetRegressor):
        x_train = x_train.values
        y_train = y_train.values.reshape(-1, 1)
        x_test = x_test.values
        y_test = y_test.values.reshape(-1, 1)
        predictor.fit(x_train, y_train, max_epochs=150)

    else:
        # Fit the model on the training data
        predictor.fit(x_train, y_train)
    # Make predictions
    y_pred = predictor.predict(x_test)
    mse = mean_squared_error(y_test, y_pred)
    return mse


def compute_mle(
    model_name: str,
    test_data: pd.DataFrame,
    synthetic_files: list[Union[str, Path, pd.DataFrame]],
    target_col: str,
    drop_cols: list[str],
    fast_run: bool = False,
    train_time: float = -1.0,
    verbose: bool = True,
) -> Result:
    for c in drop_cols:
        if c in test_data.columns:
            test_data = test_data.drop(c, axis=1)

    # SOTA for tabular data
    # AdaBoost
    # Gradient boost
    #   XGBoost
    #   LightGBM
    all_regressors = [
        ("Decision Tree", DecisionTreeRegressor, {"max_depth": 8}),
        ("Random Forest", RandomForestRegressor, {}),
        ("Gradient Boosting", GradientBoostingRegressor, {"n_estimators": 100}),
        (
            "AdaBoost",
            AdaBoostRegressor,
            {"n_estimators": 5, "estimator": RandomForestRegressor()},
        ),
        (
            "XGBoost",
            XGBRegressor,
            {
                "objective": "reg:squarederror",
                "n_estimators": 100,
                "learning_rate": 0.1,
                "max_depth": 7,
            },
        ),
        # ("TabNet", TabNetRegressor, {"verbose": 0}),
    ]
    fast_regressors = [
        ("Decision Tree", DecisionTreeRegressor, {"max_depth": 8}),
        ("Random Forest", RandomForestRegressor, {}),
        ("Gradient Boosting", GradientBoostingRegressor, {"n_estimators": 100}),
        (
            "XGBoost",
            XGBRegressor,
            {
                "objective": "reg:squarederror",
                "n_estimators": 100,
                "learning_rate": 0.1,
                "max_depth": 7,
            },
        ),
    ]
    regressors = fast_regressors if fast_run else all_regressors

    result = Result(
        model_name=model_name,
        samples=len(synthetic_files),
        estimator="mse",
        train_time=train_time,
        models=[(t[0], t[2]) for t in regressors],
    )

    loop_start: float = time.perf_counter()
    for i, synthetic_data in enumerate(synthetic_files):
        if verbose:
            print("\b" * 100, end="")
            print(f"Train run {i + 1}/{len(synthetic_files)}", end="")

        if isinstance(synthetic_data, Union[str, Path]):
            train_data = pd.read_csv(synthetic_data)
        else:
            train_data = synthetic_data
        # Drop columns from train data
        if "Unnamed: 0" in train_data.columns:
            train_data = train_data.drop("Unnamed: 0", axis=1)
        for c in drop_cols:
            if c in train_data.columns:
                train_data = train_data.drop(c, axis=1)

        # Make sure the order of columns is the same
        train_data = train_data.reindex(columns=test_data.columns)

        # Create the train data
        X_train = train_data.drop(target_col, axis=1)
        y_train = train_data[target_col]

        # Create the test data
        X_test = test_data.drop(target_col, axis=1)
        y_test = test_data[target_col]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, pred, args in regressors:
                predictor = pred(**args)
                start: float = time.perf_counter()
                mse: float = train_predictor(
                    predictor, X_train, y_train, X_test, y_test
                )
                delta: float = time.perf_counter() - start
                result.add_result(name, mse, delta)

    if verbose:
        loop_delta: float = time.perf_counter() - loop_start
        print("\b" * 100 + f"Done computing MLE in {seconds_to_string(loop_delta)}")

    return result
