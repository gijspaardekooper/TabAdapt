import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CenteredFrequencyEncoder(BaseEstimator, TransformerMixin):
    """Custom frequency encoder which performs centered frequency
    encoding to make sure every category maps to a unique value allowing
    for the encoding to be inverted correctly."""

    def __init__(self, columns=None):
        self.columns = columns
        self.centered_values_map = (
            {}
        )  # Stores the centered frequency values for each column
        self.inverse_map = {}  # Stores the inverse mapping for reconstruction
        self.sorted_freq_values = (
            {}
        )  # Stores sorted frequency values for finding the closest match

    def fit(self, X, y=None):
        """Fit the encoder to the specified columns of the DataFrame.

        :param X: data to fit the encoder to
        :param y: target values (omitted in usage)
        :return: self -> the fitted encoder
        :rtype: CenteredFrequencyEncoder
        """
        if self.columns is None:
            self.columns = X.columns.tolist()

        for col in self.columns:
            freq = X[col].value_counts(normalize=True)
            freq_sorted = freq.sort_values(ascending=False)
            cumulative: float = 0.0

            centered_values = {}
            inverse_map = {}
            for category, frequency in freq_sorted.items():
                cumulative += frequency
                centered_value = cumulative - (
                    frequency / 2
                )  # Centered value calculation
                centered_values[category] = centered_value
                inverse_map[centered_value] = category

            self.centered_values_map[col] = centered_values
            self.inverse_map[col] = inverse_map
            self.sorted_freq_values[col] = sorted(inverse_map.keys())

        return self

    def transform(self, X):
        """Transform the specified columns of the DataFrame.

        :param X: data to encode
        :return: encoded data
        """
        X_copy = X.copy()
        for col in self.columns:
            X_copy[col] = X_copy[col].map(self.centered_values_map[col])
        return X_copy

    def inverse_transform(self, X):
        """Invert the specified columns back to their original
        categories. We apply a mapping where we look for the closest
        frequency such that frequencies that are not exactly equal to
        the fitted frequencies still can be inverted.

        :param X: encoded data
        :return: inverted un-encoded data
        """
        X_copy = X.copy()
        for col in self.columns:
            freq_values = self.sorted_freq_values[col]
            # Use a lambda function to find the closest frequency value
            #  and map back to category
            X_copy[col] = X_copy[col].map(
                lambda freq: self._find_closest_category(
                    freq, freq_values, self.inverse_map[col]
                )
            )
        return X_copy

    def _find_closest_category(self, freq, freq_values, inverse_map):
        """Find the closest category based on the given frequency.

        :param freq: frequency value to map back to a category
        :param freq_values: all frequency values
        :param inverse_map: the inversion mapping
        :return: the category corresponding to the closest frequency
            value
        """
        if pd.isna(freq):
            return np.nan

        closest_freq = min(freq_values, key=lambda x: abs(x - freq))
        return inverse_map[closest_freq]

    def get_feature_names_out(self, input_features=None):
        """Get the output feature names for the transformation. We keep
        column names the same.

        :param input_features: list of input feature (e.g. column names)
        :return: list of transformed feature names
        """
        if input_features is None:
            input_features = self.columns
        return input_features
