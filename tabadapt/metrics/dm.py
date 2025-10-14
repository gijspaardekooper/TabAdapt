import time
from pathlib import Path
from typing import Optional, Union

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from tabadapt.shared.datasets import DEFAULT_CLASSIFIERS, Dataset
from tabadapt.shared.helpers import seconds_to_string
from tabadapt.shared.result import Result


def compute_dm(
    model_name: str,
    synthetic_files: list[Union[str, Path, pd.DataFrame]],
    drop_cols: list[str],
    dataset: Optional[Dataset] = None,
    df_test: Optional[pd.DataFrame] = None,
    use_default_classifiers: bool = False,
    train_time: float = -1.0,
    prefix: Optional[str] = None,
    verbose: bool = True,
) -> Result:
    synthetic_files = [
        df.copy(deep=True) if isinstance(df, pd.DataFrame) else df
        for df in synthetic_files
    ]

    if dataset is None and df_test is None:
        raise ValueError("Both dataset and df_test are None!")
    if dataset is None:
        test_data = df_test
        use_default_classifiers = True  # Cannot use the dataset classifiers
    else:
        test_data = dataset.get_test_df()
    test_data = test_data.copy(deep=True)

    for c in drop_cols:
        if c in test_data.columns:
            test_data = test_data.drop(c, axis=1)

    df_test = test_data
    target: str = "target"
    df_test[target] = 1

    classifiers: list[tuple[str, type, dict]]
    if use_default_classifiers:
        classifiers = DEFAULT_CLASSIFIERS
    else:
        classifiers = dataset.dm_classifiers

    result = Result(
        model_name=model_name,
        samples=len(synthetic_files),
        estimator="acc",
        train_time=train_time,
        models=[(t[0], t[2]) for t in classifiers],
    )

    prefix = prefix or ""
    loop_start: float = time.perf_counter()
    for i, synthetic_data in enumerate(synthetic_files):
        if verbose:
            print("\b" * 100, end="")
            print(f"{prefix}DM train run {i + 1}/{len(synthetic_files)}", end="")

        if isinstance(synthetic_data, Union[str, Path]):
            train_data = pd.read_csv(synthetic_data)
        else:
            train_data = synthetic_data

        train_data[target] = 0

        for c in drop_cols:
            if c in train_data.columns:
                train_data = train_data.drop(c, axis=1)

        # Make sure the order of columns is the same
        train_data = train_data.reindex(columns=test_data.columns)

        combined_df = pd.concat([df_test, train_data], ignore_index=True)

        # print(f"{prefix} DM test: {df_test.columns.tolist()} {drop_cols=}")
        # print(f"{prefix} DM synth: {train_data.columns.tolist()}")

        # Split into train and test sets with balanced samples based on "target"
        train_df, test_df = train_test_split(
            combined_df,
            test_size=0.33,
            stratify=combined_df[target],
            random_state=42,
        )

        # Separate features and target
        X_train = train_df.drop(target, axis=1)
        y_train = train_df[target]

        X_test = test_df.drop(target, axis=1)
        y_test = test_df[target]

        for name, clf, kwargs in classifiers:
            classifier = clf(**kwargs)
            start: float = time.perf_counter()
            classifier.fit(X_train, y_train)
            # Predict the labels for the test data
            y_pred = classifier.predict(X_test)
            # Calculate and report the accuracy
            accuracy: float = accuracy_score(y_test, y_pred)

            delta: float = time.perf_counter() - start

            result.add_result(name, accuracy, delta)

    if verbose:
        loop_delta: float = time.perf_counter() - loop_start
        print(f" done computing DM in {seconds_to_string(loop_delta)}")

    return result
