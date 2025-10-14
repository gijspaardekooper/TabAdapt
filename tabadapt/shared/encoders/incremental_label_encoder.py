import math
from typing import Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class IncrementalLabelEncoder(BaseEstimator, TransformerMixin):
    """Simple label encoder which can handle new values by returning the
    latest label ID (which are integers starting from 0) + 1."""

    def __init__(self):
        self.label_to_int = {}
        self.int_to_label = []

    def fit(self, X, y=None):
        unique_labels = pd.Series(X).unique()
        self.label_to_int = {label: i for i, label in enumerate(unique_labels)}
        self.int_to_label = list(unique_labels)
        return self

    def transform(self, X):
        X = pd.Series(X)
        result = []
        for label in X:
            if isinstance(label, Union[int, float]) and math.isnan(label):
                label = np.nan

            if label not in self.label_to_int:
                new_int = len(self.label_to_int)
                self.label_to_int[label] = new_int
                self.int_to_label.append(label)
            result.append(self.label_to_int[label])
        return np.array(result).reshape(-1, 1)

    def inverse_transform(self, X):
        X = np.array(X).flatten()
        return [self.int_to_label[int(i)] for i in X]


class IncrementalLabelEncoderFull(BaseEstimator, TransformerMixin):
    """Simple label encoder which can handle new values by returning the
    latest label ID (which are integers starting from 0) + 1."""

    def __init__(self, columns: list[str]):
        self.columns: list[str] = columns
        # Maps columns names to IncrementalLabelEncoder objects
        self.encoders: dict[str, IncrementalLabelEncoder] = {}

    def fit(self, X, y=None):
        for col in self.columns:
            encoder = IncrementalLabelEncoder()
            encoder.fit(X[col])
            self.encoders[col] = encoder
        return self

    def transform(self, X):
        X = X.copy(deep=True)
        for col in self.columns:
            X[col] = self.encoders[col].transform(X[col])
        return X

    def inverse_transform(self, X):
        X = X.copy(deep=True)
        for col in self.columns:
            X[col] = self.encoders[col].inverse_transform(X[col])
        return X


if __name__ == "__main__":
    simple_data = {
        "col1": ["A", "B", "A", "A"],
    }
    encoder = IncrementalLabelEncoderFull(columns=["col1"])
    df = pd.DataFrame(data=simple_data)
    print(df.head())

    df_enc = encoder.fit_transform(df)
    print(df_enc.head())
