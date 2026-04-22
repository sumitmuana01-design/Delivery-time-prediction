from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_generator import save_synthetic_dataset
from src.feature_engineering import engineer_features


TARGET_COLUMN = "delivery_time_min"


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        save_synthetic_dataset(path)
    return pd.read_csv(path)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    for column in cleaned.select_dtypes(include=["object"]).columns:
        if cleaned[column].isna().any():
            cleaned[column] = cleaned[column].fillna(cleaned[column].mode().iloc[0])

    for column in cleaned.select_dtypes(exclude=["object"]).columns:
        if cleaned[column].isna().any():
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    return cleaned


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    cleaned = clean_dataset(df)
    engineered = engineer_features(cleaned)
    X = engineered.drop(columns=[TARGET_COLUMN])
    y = engineered[TARGET_COLUMN]
    return X, y


def get_feature_lists(X: pd.DataFrame) -> Tuple[list[str], list[str]]:
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numerical_cols = [col for col in X.columns if col not in categorical_cols]
    return categorical_cols, numerical_cols


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_cols, numerical_cols = get_feature_lists(X)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical_transformer, categorical_cols),
            ("numerical", numerical_transformer, numerical_cols),
        ]
    )
    return preprocessor


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
