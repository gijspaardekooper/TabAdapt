import math
from typing import Optional

import numpy as np
from sklearn.base import TransformerMixin


class NaNEncoder(TransformerMixin):
    def __init__(self, columns=None):
        self.columns = columns
        self.nan_filler: Optional[float] = None

    def fit(self, X, y=None):
        if self.columns is None:
            self.columns = X.columns.tolist()

        nan_filler: float = -1.0
        all_values = X[self.columns].values.flatten()
        while nan_filler in all_values:
            nan_filler -= 1.0
        self.nan_filler = nan_filler

        return self

    def transform(self, X):
        if self.nan_filler is None:
            raise ValueError(
                "NaN filler value not set! First call fit() before"
                " calling transform()"
            )
        X_copy = X.copy()
        return X_copy.fillna(self.nan_filler)

    def inverse_transform(self, X):
        return X.map(
            lambda x: (
                np.nan
                if isinstance(x, float) and math.isclose(x, self.nan_filler)
                else x
            )
        )
