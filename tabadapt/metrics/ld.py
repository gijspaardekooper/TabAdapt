import time
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from realtabformer.rtf_metrics.detection_metrics import RandomForestDetection
from tabadapt.shared.helpers import seconds_to_string
from tabadapt.shared.result import Result


def compute_ld(
    model_name: str,
    synthetic_files: list[Union[str, Path, pd.DataFrame]],
    drop_cols: list[str],
    df_test: pd.DataFrame,
    train_time: float = -1.0,
    prefix: Optional[str] = None,
) -> Result:
    synthetic_files = [
        df.copy(deep=True) if isinstance(df, pd.DataFrame) else df
        for df in synthetic_files
    ]
    df_test = df_test.copy(deep=True)

    # Drop the specified columns
    for c in drop_cols:
        if c in df_test.columns:
            df_test = df_test.drop(c, axis=1)

    # Create the detection metric and the Result object
    num_samples: int = len(synthetic_files)
    result = Result(
        model_name=model_name,
        samples=num_samples,
        estimator="ld",
        train_time=train_time,
        models=[
            ("RandomForestDetection", {}),
        ],
    )

    prefix = prefix or ""
    clf_name: str = "Random Forest"
    start: float = time.perf_counter()
    for i, synthetic_data in enumerate(synthetic_files):
        print("\b" * 100, end="")
        print(f"{prefix}LD train run {i + 1}/{len(synthetic_files)}", end="")

        lm = RandomForestDetection()
        if isinstance(synthetic_data, Union[str, Path]):
            train_data = pd.read_csv(synthetic_data)
        else:
            train_data = synthetic_data
        for c in drop_cols:
            if c in train_data:
                train_data = train_data.drop(c, axis=1)

        train_data = train_data.reindex(columns=df_test.columns)
        ld_start: float = time.perf_counter()
        try:
            ld: float = lm.compute(real_data=df_test, synthetic_data=train_data)
        except (ValueError, TypeError):
            print(
                f"REAL columns: {df_test.columns.tolist()}" f" (shape: {df_test.shape})"
            )
            print(df_test.head())
            print()
            print(
                f"SYNTH columns: {train_data.columns.tolist()}"
                f" (shape: {train_data.shape})"
            )
            print(train_data.head())
            raise

        ld_delta: float = time.perf_counter() - ld_start
        result.add_result(model=clf_name, score=ld, train_time=ld_delta)

    delta: float = time.perf_counter() - start
    print(f" done computing LD in {seconds_to_string(delta)}")
    return result
