"""
Preprocessing shared by train.py and app.py.

Keeping it in ONE place guarantees that a customer typed into the web form is
transformed exactly the same way as the rows the model was trained on.
"""
import pandas as pd

TARGET = "Exited"


def encode_features(df: pd.DataFrame, gender_encoder, geography_encoder) -> pd.DataFrame:
    """Turn the two text columns into numbers. The encoders must already be fitted."""
    data = df.copy()

    # Label Encoding: Gender has two values, so one 0/1 column is enough
    data["Gender"] = gender_encoder.transform(data["Gender"])

    # One-Hot Encoding: Geography has no natural order, so each country gets its
    # own 0/1 column (otherwise the model might think Spain > Germany > France)
    one_hot = geography_encoder.transform(data[["Geography"]])
    one_hot = pd.DataFrame(
        one_hot,
        columns=geography_encoder.get_feature_names_out(["Geography"]),
        index=data.index,
    )
    return pd.concat([data.drop(columns="Geography"), one_hot], axis=1)
