import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)


def prepare_features(
    df: pd.DataFrame,
    target: str,
    drop_columns: list[str],
):

    df = df.copy()

    # Convert Total Charges into numeric values
    df["Total Charges"] = pd.to_numeric(
        df["Total Charges"],
        errors="coerce",
    )

    # Remove unnecessary columns
    df = df.drop(
        columns=drop_columns,
        errors="ignore",
    )

    # Separate features and target
    X = df.drop(columns=[target])
    y = df[target]

    return X, y


def build_preprocessor(X: pd.DataFrame):

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_columns,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            ),
        ]
    )

    return preprocessor