from typing import Optional

import pandas as pd
from sklearn.preprocessing import OneHotEncoder


def one_hot_encode_df(
    df: pd.DataFrame,
    categorical_cols: list[str],
    enc: Optional[OneHotEncoder] = None,
) -> tuple[OneHotEncoder, pd.DataFrame]:
    if enc is None:
        enc = OneHotEncoder(handle_unknown="ignore")
        enc_data = enc.fit_transform(df[categorical_cols])
    else:
        enc_data = enc.transform(df[categorical_cols])

    print(f"Type of encoded data: {type(enc_data)}")
    enc_data = enc_data.toarray()
    enc_column_names = enc.get_feature_names_out(categorical_cols)
    df_enc = pd.DataFrame(enc_data, columns=enc_column_names)
    numerical_cols = [c for c in df.columns if c not in categorical_cols]
    df_enc = pd.concat([df[numerical_cols], df_enc], axis=1)
    return enc, df_enc


# enc_train = encoder.fit_transform(df_train[categorical_cols])
# enc_train = enc_train.toarray()
# enc_column_names = encoder.get_feature_names_out(categorical_cols)
# df_enc_train = pd.DataFrame(enc_train, columns=enc_column_names)
# df_train_encoded = pd.concat([df_train[numerical_cols], df_enc_train], axis=1)
