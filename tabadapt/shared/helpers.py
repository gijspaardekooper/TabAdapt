import json
import math
from datetime import datetime
from typing import Optional

import pandas as pd
import psutil
import torch
from pympler import asizeof
from sklearn.preprocessing import OneHotEncoder


def seconds_to_string(total_seconds: float) -> str:
    """Convert a given number of seconds to a formatted representation.
    If dealing with less than 1 second a nano-, micro- or millisecond
    representation is used based on the magnitude.

    :param total_seconds: total number of seconds
    :return: the formatted string
    """
    if total_seconds < 1e-6:
        return f"{int(total_seconds * 1e9)} ns"
    elif total_seconds < 1e-3:
        return f"{total_seconds * 1e6:.1f} µs"
    elif total_seconds < 1:
        return f"{total_seconds * 1e3:.2f} ms"

    seconds = int(total_seconds)
    days = seconds // 86400
    seconds %= 86400
    hours = seconds // 3600
    seconds %= 3600
    minutes = seconds // 60
    seconds %= 60

    result = []
    if days:
        result.append(f"{days} day{'s' if days > 1 else ''} ")
    if hours:
        result.append(f"{hours:02}h ")
    if minutes:
        result.append(f"{minutes:02}m ")
    result.append(f"{seconds:02}s")

    return "".join(result)


def get_current_time_str() -> str:
    """Return the current time in the HH:MM:SS format.
    Example: 18:56:11

    :return: time as string
    """
    return datetime.now().strftime("%H:%M:%S")


def is_json_serializable(data: dict) -> bool:
    """Check if a given dictionary can be converted to a JSON object.

    :param data: data to serialize
    :return: whether data can be converted
    """
    try:
        json.dumps(data)
        return True
    except (TypeError, OverflowError):
        return False


def floats_are_equal(val1: float, val2: float) -> bool:
    """Check whether two floats are equal by using a small tolerance.

    :param val1: value to compare
    :param val2: value to compare
    :return: whether the given values are (almost) equal
    """
    return math.isclose(val1, val2, abs_tol=1e-5)


def analyze_df(df: pd.DataFrame, name: str | None = None) -> None:
    name = name or ""
    df_name: str = f"DF Stats {name}"
    print(df_name)
    rows, columns = df.shape
    print(f"\trows: {rows:,}")
    col_list: list[str] = df.columns.tolist()
    print(f"\tcolumns: {columns:,} : {col_list}")

    longest_col_name: str = max(col_list, key=len)
    col_n: int = len(longest_col_name) + 2
    header_str: str = f"{'Column':<{col_n}}{'Type':>8}{'# Unique':>10}{'NaNs':>8}"
    print(header_str)
    print(f"{'':-<{len(header_str)}}")
    for col in df.columns:
        col_type: str = str(df[col].dtype)
        unique: int = df[col].nunique()
        unique_str: str = f"{unique:,}"
        nans: int = df[col].isna().sum()
        nan_str = f"{nans:,}" if nans > 0 else "-"
        print(f"{col:<{col_n}}{col_type:>8}{unique_str:>10}{nan_str:>8}")
    print("\n")


def get_size_representation(obj: object) -> str:
    """Return the size of the given object in a human-readable
    format."""
    size_in_bytes: int = asizeof.asizeof(obj)
    if size_in_bytes >= 1024**3:
        size_in_gib = size_in_bytes / (1024**3)
        return f"{size_in_gib:.1f} GiB"
    elif size_in_bytes >= 1024**2:
        size_in_mib = size_in_bytes / (1024**2)
        return f"{size_in_mib:.1f} MiB"
    elif size_in_bytes >= 1024:
        size_in_kib = size_in_bytes / 1024
        return f"{size_in_kib:.1f} KiB"
    return f"{size_in_bytes} Bytes"


def print_memory_stats():
    print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print(f"GPU memory cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
    print(f"System memory used: {psutil.Process().memory_info().rss / 1e9:.2f} GB")


def one_hot_encode_df(
    df: pd.DataFrame,
    categorical_cols: list[str],
    encoder: Optional[OneHotEncoder] = None,
) -> tuple[pd.DataFrame, OneHotEncoder]:
    numerical_cols: list[str] = [
        col for col in df.columns if col not in categorical_cols
    ]

    if encoder is None:
        encoder = OneHotEncoder(handle_unknown="ignore")
        enc_data = encoder.fit_transform(df[categorical_cols])
    else:
        enc_data = encoder.transform(df[categorical_cols])

    enc_data = enc_data.toarray()
    enc_column_names = encoder.get_feature_names_out(categorical_cols)
    df_enc = pd.DataFrame(enc_data, columns=enc_column_names)
    df_enc_full = pd.concat([df[numerical_cols], df_enc], axis=1)
    return df_enc_full, encoder


def sample_parent_and_child(
    full_parent_df: pd.DataFrame,
    full_child_df: pd.DataFrame,
    id_col: str,
    sample_length: int,
    num_samples: int = 5,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    _parent_dfs: list[pd.DataFrame] = []
    _child_dfs: list[pd.DataFrame] = []

    for i in range(num_samples):
        _parent_sample: pd.DataFrame = full_parent_df.sample(
            n=sample_length
        )  # , random_state=i)
        _child_sample: pd.DataFrame = full_child_df[
            full_child_df[id_col].isin(full_parent_df[id_col])
        ]
        _parent_dfs.append(_parent_sample)
        _child_dfs.append(_child_sample)

    return _parent_dfs, _child_dfs
