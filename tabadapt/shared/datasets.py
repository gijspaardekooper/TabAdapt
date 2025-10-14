from enum import Enum
from pathlib import Path
from typing import Callable, Optional

import joblib
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from definitions import DATASETS_DIR
from tabadapt.shared.encoders import (
    CenteredFrequencyEncoder,
    IncrementalLabelEncoderFull,
)


class Encoding(Enum):
    NO_ENC = "normal"
    ONE_HOT = "one_hot_enc"
    FREQ = "frequency_enc"
    LABEL = "label_enc"

    def get_enc_repr(self) -> str:
        if self.value == Encoding.NO_ENC.value:
            return ""
        return str(self.name).replace("_", " ").title()


DEFAULT_CLASSIFIERS = [
    ("Decision Tree", DecisionTreeClassifier, {}),
    ("Random Forest", RandomForestClassifier, {}),
    ("Gradient Boosting", GradientBoostingClassifier, {}),
    ("AdaBoost", AdaBoostClassifier, {}),
    ("XGBoost", XGBClassifier, {}),
]


class Dataset:
    def __init__(
        self,
        name: str,
        encodings: list[Encoding],
        test_encoding: Encoding,
        dm_classifiers: list[tuple[str, type, dict]],
        categorical_cols: list[str],
        numerical_cols: list[str],
        target_col: str | None = None,
    ):
        self.name: str = name
        self.dataset_meta: dict = {
            "relation_order": [
                [
                    None,
                    self.name,
                ]
            ],
            "tables": {self.name: {"children": [], "parents": []}},
        }
        self.encodings: list[Encoding] = encodings
        self.test_encoding = test_encoding
        self.dm_classifiers: list[tuple[str, type, dict]] = dm_classifiers
        self.categorical_cols: list[str] = categorical_cols
        self.numerical_cols: list[str] = numerical_cols
        self.target_col: str | None = target_col

        self.base_dir: Path = DATASETS_DIR / self.name
        self.normal_dfs: tuple[pd.DataFrame, pd.DataFrame] = self._load_dfs(
            encoding=Encoding.NO_ENC
        )
        self.one_hot_dfs: Optional[tuple[pd.DataFrame, pd.DataFrame]] = None
        self.freq_dfs: Optional[tuple[pd.DataFrame, pd.DataFrame]] = None
        self.label_dfs: Optional[tuple[pd.DataFrame, pd.DataFrame]] = None

        self.enc_map: dict[
            Encoding, tuple[tuple[pd.DataFrame, pd.DataFrame], Callable]
        ] = {
            Encoding.NO_ENC: (self.normal_dfs, lambda df: df),
        }
        self.inv_map: dict[Encoding, Callable] = {
            Encoding.NO_ENC: lambda df: df,
        }

        self._oh_encoder: Optional[OneHotEncoder] = None
        if Encoding.ONE_HOT in encodings:
            oh_path: Path = (
                self.base_dir / f"{Encoding.ONE_HOT.value}/one_hot_encoder.pkl"
            )
            self._oh_encoder = joblib.load(oh_path)
            self.one_hot_dfs = self._load_dfs(encoding=Encoding.ONE_HOT)
            self.enc_map[Encoding.ONE_HOT] = (
                self.one_hot_dfs,
                self.apply_one_hot_encoding,
            )
            self.inv_map[Encoding.ONE_HOT] = self.inverse_one_hot_encoding

        self._frequency_encoder: Optional[CenteredFrequencyEncoder] = None
        if Encoding.FREQ in encodings:
            freq_path: Path = self.base_dir / f"{Encoding.FREQ.value}/freq_encoder.pkl"
            self._frequency_encoder = joblib.load(freq_path)
            self.freq_dfs = self._load_dfs(encoding=Encoding.FREQ)
            self.enc_map[Encoding.FREQ] = (self.freq_dfs, self.apply_freq_encoding)
            self.inv_map[Encoding.FREQ] = self.inverse_freq_encoding

        self._label_encoder: Optional[IncrementalLabelEncoderFull] = None
        if Encoding.LABEL in encodings:
            label_path: Path = (
                self.base_dir / f"{Encoding.LABEL.value}/label_encoder.pkl"
            )
            self._label_encoder = joblib.load(label_path)
            self.label_dfs = self._load_dfs(encoding=Encoding.LABEL)
            self.enc_map[Encoding.LABEL] = (self.label_dfs, self.apply_label_encoding)
            self.inv_map[Encoding.LABEL] = self.inverse_label_encoding

    def _load_dfs(self, encoding: Encoding) -> tuple[pd.DataFrame, pd.DataFrame]:
        encoding_dir: Path = self.base_dir / encoding.value
        return (
            pd.read_csv(encoding_dir / f"{self.name}_train.csv"),
            pd.read_csv(encoding_dir / f"{self.name}_test.csv"),
        )

    @property
    def one_hot_encoder(self) -> OneHotEncoder:
        return self._oh_encoder

    @property
    def frequency_encoder(self) -> CenteredFrequencyEncoder:
        return self._frequency_encoder

    @property
    def label_encoder(self) -> IncrementalLabelEncoderFull:
        return self._label_encoder

    def get_dfs(self, encoding: Encoding) -> tuple[pd.DataFrame, pd.DataFrame]:
        if encoding not in self.enc_map:
            raise ValueError(f"{self.name} does not support encoding: {encoding}")
        return self.enc_map[encoding][0]

    def get_normal_dfs(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return self.normal_dfs

    def get_one_hot_encoded_dfs(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return self.one_hot_dfs

    def get_frequency_encoded_dfs(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return self.freq_dfs

    def get_label_encoded_dfs(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return self.label_dfs

    def get_test_df(self) -> pd.DataFrame:
        dfs, _ = self.enc_map.get(self.test_encoding)
        return dfs[1].copy()

    def convert_to_test_format(self, df: pd.DataFrame, enc: Encoding) -> pd.DataFrame:
        if enc == self.test_encoding:
            return (
                df  # No encoding needed since DF is already in same encoding as test DF
            )
        if enc not in self.inv_map:
            raise ValueError(
                f"{self.name} does not have an inverse function for encoding: {enc}"
            )
        df_inv = self.inv_map.get(enc)(df)
        return self.enc_map[self.test_encoding][1](df_inv)

        # elif enc == Encoding.ONE_HOT:
        #     df_normal = self.inverse_one_hot_encoding(df=df)
        #
        # if enc == Encoding.NO_ENC:
        #     return self.apply_one_hot_encoding(df=df)
        # elif enc == Encoding.ONE_HOT:
        #     return df  # No encoding needed
        # elif enc == Encoding.FREQ:
        #     df_inv: pd.DataFrame = self.inverse_freq_encoding(df=df)
        #     return self.apply_one_hot_encoding(df=df_inv)

    def apply_one_hot_encoding(self, df: pd.DataFrame) -> pd.DataFrame:
        enc = self.one_hot_encoder.transform(df[self.categorical_cols]).toarray()
        enc_column_names = self.one_hot_encoder.get_feature_names_out(
            self.categorical_cols
        )
        df_enc = pd.DataFrame(enc, columns=enc_column_names)
        return pd.concat([df[self.numerical_cols], df_enc], axis=1)

    def inverse_one_hot_encoding(self, df: pd.DataFrame) -> pd.DataFrame:
        inv_cols_one_hot = [
            col
            for col in df.columns
            if col not in self.numerical_cols
            and (col != self.target_col if self.target_col is not None else True)
        ]
        one_hot_inv = self.one_hot_encoder.inverse_transform(df[inv_cols_one_hot])
        df_one_hot_inv = pd.DataFrame(one_hot_inv, columns=self.categorical_cols)
        df_one_hot_inv = pd.concat([df[self.numerical_cols], df_one_hot_inv], axis=1)
        if self.target_col is not None:
            df_one_hot_inv[self.target_col] = df[self.target_col]
        return df_one_hot_inv

    def apply_freq_encoding(self, df: pd.DataFrame) -> pd.DataFrame:
        enc = self.frequency_encoder.transform(df[self.categorical_cols])
        enc_column_names = self.frequency_encoder.get_feature_names_out(
            self.categorical_cols
        )
        df_enc = pd.DataFrame(enc, columns=enc_column_names)
        return pd.concat([df[self.numerical_cols], df_enc], axis=1)

    def inverse_freq_encoding(self, df: pd.DataFrame) -> pd.DataFrame:
        freq_inv = self.frequency_encoder.inverse_transform(df[self.categorical_cols])
        return pd.concat([df[self.numerical_cols], freq_inv], axis=1)

    def apply_label_encoding(self, df: pd.DataFrame) -> pd.DataFrame:
        df_out: pd.DataFrame = df.copy(deep=True)
        return self.label_encoder.transform(df_out)

    def inverse_label_encoding(self, df: pd.DataFrame) -> pd.DataFrame:
        df_out: pd.DataFrame = df.copy(deep=True)
        # print(f"DF columns: {df.columns.tolist()}")
        # print(f"Label encoder columns: {self.label_encoder.columns}")
        return self.label_encoder.inverse_transform(df_out)


df_bc_train = pd.read_csv(DATASETS_DIR / "breast_cancer/normal/breast_cancer_train.csv")
BREAST_CANCER_DATASET = Dataset(
    name="breast_cancer",
    encodings=[Encoding.NO_ENC],
    test_encoding=Encoding.NO_ENC,
    dm_classifiers=[
        ("Decision Tree", DecisionTreeClassifier, {"max_depth": 2}),
        ("Random Forest", RandomForestClassifier, {"max_depth": 8}),
        ("Gradient Boosting", GradientBoostingClassifier, {"n_estimators": 75}),
        (
            "AdaBoost",
            AdaBoostClassifier,
            {"n_estimators": 75, "estimator": RandomForestClassifier()},
        ),
        ("XGBoost", XGBClassifier, {"n_estimators": 75}),
    ],
    categorical_cols=[],
    numerical_cols=df_bc_train.columns.tolist(),
    target_col="target",
)

CALIFORNIA_DATASET = Dataset(
    name="california_housing",
    encodings=[Encoding.NO_ENC],
    test_encoding=Encoding.NO_ENC,
    dm_classifiers=[
        ("Decision Tree", DecisionTreeClassifier, {"max_depth": 3}),
        ("Random Forest", RandomForestClassifier, {"max_depth": 7}),
        ("Gradient Boosting", GradientBoostingClassifier, {"n_estimators": 100}),
        (
            "AdaBoost",
            AdaBoostClassifier,
            {"n_estimators": 5, "estimator": DecisionTreeClassifier(max_depth=5)},
        ),
        ("XGBoost", XGBClassifier, {}),
    ],
    categorical_cols=[],
    numerical_cols=[
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude",
        "MedHouseVal",
    ],
    target_col="MedHouseVal",
)

ADULT_DATASET = Dataset(
    name="adult",
    encodings=[Encoding.NO_ENC, Encoding.FREQ, Encoding.ONE_HOT, Encoding.LABEL],
    test_encoding=Encoding.ONE_HOT,
    dm_classifiers=[
        ("Decision Tree", DecisionTreeClassifier, {"max_depth": 4}),
        ("Random Forest", RandomForestClassifier, {"max_depth": 8}),
        ("Gradient Boosting", GradientBoostingClassifier, {"n_estimators": 100}),
        (
            "AdaBoost",
            AdaBoostClassifier,
            {"n_estimators": 5, "estimator": RandomForestClassifier(max_depth=2)},
        ),
        ("XGBoost", XGBClassifier, {}),
    ],
    categorical_cols=[
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native-country",
    ],
    numerical_cols=[
        "age",
        "fnlwgt",
        "education-num",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
        "income",
    ],
    target_col="income",
)

SHOPPERS_DATASET = Dataset(
    name="shoppers_v3",
    encodings=[Encoding.NO_ENC, Encoding.ONE_HOT],
    test_encoding=Encoding.ONE_HOT,
    dm_classifiers=[
        ("Decision Tree", DecisionTreeClassifier, {"max_depth": 3}),
        ("Random Forest", RandomForestClassifier, {"max_depth": 1}),
        ("Gradient Boosting", GradientBoostingClassifier, {"n_estimators": 100}),
        (
            "AdaBoost",
            AdaBoostClassifier,
            {"n_estimators": 5, "estimator": DecisionTreeClassifier(max_depth=5)},
        ),
        ("XGBoost", XGBClassifier, {}),
    ],
    categorical_cols=[
        "Month",
        "OperatingSystems",
        "Browser",
        "Region",
        "TrafficType",
        "VisitorType",
    ],
    numerical_cols=[
        "Administrative",
        "Administrative_Duration",
        "Informational",
        "Informational_Duration",
        "ProductRelated",
        "ProductRelated_Duration",
        "BounceRates",
        "ExitRates",
        "PageValues",
        "SpecialDay",
        "Weekend",  # Binary column
        "Revenue",  # Binary column
    ],
    target_col="Revenue",
)

MAGIC_DATASET = Dataset(
    name="magic",
    encodings=[Encoding.NO_ENC],
    test_encoding=Encoding.NO_ENC,
    dm_classifiers=[
        ("Decision Tree", DecisionTreeClassifier, {"max_depth": 2}),
        ("Random Forest", RandomForestClassifier, {"max_depth": 2}),
        ("Gradient Boosting", GradientBoostingClassifier, {"n_estimators": 100}),
        (
            "AdaBoost",
            AdaBoostClassifier,
            {"n_estimators": 5, "estimator": RandomForestClassifier(max_depth=5)},
        ),
        ("XGBoost", XGBClassifier, {}),
    ],
    categorical_cols=[],
    numerical_cols=[
        "fLength",
        "fWidth",
        "fSize",
        "fConc",
        "fConc1",
        "fAsym",
        "fM3Long",
        "fM3Trans",
        "fAlpha",
        "fDist",
        "class",
    ],
    target_col="class",
)

# All categorical columns: ['StoreType', 'Assortment', 'PromoInterval', 'DayOfWeek', 'Date', 'StateHoliday']
# All numerical columns: ['Store', 'CompetitionDistance', 'CompetitionOpenSinceMonth', 'CompetitionOpenSinceYear', 'Promo2', 'Promo2SinceWeek', 'Promo2SinceYear', 'Sales', 'Customers', 'Open', 'Promo', 'SchoolHoliday']
ROSSMANN_MERGED_DATASET = Dataset(
    name="rossmann_rtf_merged",
    encodings=[Encoding.NO_ENC, Encoding.LABEL, Encoding.ONE_HOT, Encoding.FREQ],
    test_encoding=Encoding.ONE_HOT,
    dm_classifiers=[
        ("Decision Tree", DecisionTreeClassifier, {"max_depth": 2}),
        ("Random Forest", RandomForestClassifier, {"max_depth": 2}),
        ("Gradient Boosting", GradientBoostingClassifier, {"n_estimators": 100}),
        (
            "AdaBoost",
            AdaBoostClassifier,
            {"n_estimators": 5, "estimator": RandomForestClassifier(max_depth=5)},
        ),
        ("XGBoost", XGBClassifier, {}),
    ],
    categorical_cols=[
        "StoreType",
        "Assortment",
        "PromoInterval",
        "DayOfWeek",
        "Date",
        "StateHoliday",
    ],
    numerical_cols=[
        "Store",
        "CompetitionDistance",
        "CompetitionOpenSinceMonth",
        "CompetitionOpenSinceYear",
        "Promo2",
        "Promo2SinceWeek",
        "Promo2SinceYear",
        "Sales",
        "Customers",
        "Open",
        "Promo",
        "SchoolHoliday",
    ],
)

FTP_MERGED_DATASET = Dataset(
    name="ftp_merged",
    encodings=[Encoding.NO_ENC, Encoding.LABEL],  # , Encoding.ONE_HOT, Encoding.FREQ],
    test_encoding=Encoding.ONE_HOT,
    dm_classifiers=[
        ("Decision Tree", DecisionTreeClassifier, {"max_depth": 2}),
        ("Random Forest", RandomForestClassifier, {"max_depth": 2}),
        ("Gradient Boosting", GradientBoostingClassifier, {"n_estimators": 100}),
        (
            "AdaBoost",
            AdaBoostClassifier,
            {"n_estimators": 5, "estimator": RandomForestClassifier(max_depth=5)},
        ),
        ("XGBoost", XGBClassifier, {}),
    ],
    categorical_cols=[
        "gender",
        "sequence_order",
        "category_a",
        "category_b",
        "category_c",
        "category_d",
    ],
    numerical_cols=["session_id", "start_time", "end_time"],
)

if __name__ == "__main__":
    print("Adult Dataset")
    adult_dataset: Dataset = ADULT_DATASET

    # print("\n--- One-Hot Encoding ---")
    # df_test = adult_dataset.get_test_df()
    # print(f"Test DF: {type(df_test)}")
    # df1 = adult_dataset.inverse_one_hot_encoding(df=df_test)
    # df2 = adult_dataset.apply_one_hot_encoding(df=df1)
    # res = df_test.sort_index(axis=1).equals(df2.sort_index(axis=1))
    # print(f"DF equal test 1: {res}")
    # df3 = adult_dataset.inverse_one_hot_encoding(df=df_test)
    # df3 = adult_dataset.apply_freq_encoding(df=df3)
    # df3 = adult_dataset.inverse_freq_encoding(df=df3)
    # df3 = adult_dataset.apply_one_hot_encoding(df=df3)
    # res2 = df_test.sort_index(axis=1).equals(df3.sort_index(axis=1))
    # print(f"DF equal test 2: {res2}")

    # print("\n--- Label Encoding ---")
    # df_test = adult_dataset.get_test_df()
    # print(f"Categorical columns: {adult_dataset.categorical_cols}")
    # df_adult_label = adult_dataset.inverse_one_hot_encoding(df=df_test)
    # print(f"Non encoded columns ({df_adult_label.shape}): {df_adult_label.columns.tolist()}")
    # df_adult_label_encoded = adult_dataset.apply_label_encoding(df=df_adult_label)
    # print(f"Encoded columns ({df_adult_label_encoded.shape}): {df_adult_label_encoded.columns.tolist()}")
    # print(df_adult_label_encoded.head())
    #
    # df_adult_label_test = adult_dataset.get_label_encoded_dfs()[0]
    # print(f"Label encoded columns: {df_adult_label_test.columns.tolist()}")
    # print(f"Indirect label encoded columns: {adult_dataset.apply_label_encoding(adult_dataset.get_normal_dfs()[1]).columns.tolist()}")
    # print(adult_dataset.get_label_encoded_dfs()[1].columns.tolist())
    # df_adult_label = adult_dataset.apply_label_encoding(df_adult_label)
    # df_adult_label_inv = adult_dataset.inverse_label_encoding(df_adult_label)
    # adult_label_eq = df_adult_label.sort_index(axis=1).equals(df_adult_label_inv.sort_index(axis=1))
    # print(f"DF Adult label equal: {adult_label_eq}")
    # print(pd.concat([df_adult_label, df_adult_label_inv]).drop_duplicates(keep=False))

    df_adult_label_train, df_adult_label_test = adult_dataset.get_label_encoded_dfs()
    print(f"Label encoded train columns: {df_adult_label_train.columns.tolist()}")
    print(f"Label encoded test columns: {df_adult_label_test.columns.tolist()}")

    # print("\n\nCali Dataset")
    # cali_dataset: Dataset = CALIFORNIA_DATASET
    # df_test_cali = cali_dataset.get_test_df()
    # print(f"Test DF: {type(df_test_cali)}")
    # df_test_cali2 = cali_dataset.convert_to_test_format(df_test_cali, enc=Encoding.NO_ENC)
    # print(f"Test DF 2: {type(df_test_cali2)}")
    # print(f"DFs equal: {df_test_cali.sort_index(axis=1).equals(df_test_cali2.sort_index(axis=1))}")
