
import io
import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
from botocore.config import Config
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "price"
TRAIN_SNAPSHOT = "2026-03-21"
TEST_SNAPSHOT = "2026-09-17"

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

class PrepareColumns(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for column in NUMERIC_FEATURES:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        for column in CATEGORICAL_FEATURES:
            text = frame[column].astype(str).str.strip()
            text = text.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})
            frame[column] = text
        return frame


def _one_hot(max_categories: int | None = None) -> OneHotEncoder:
    kwargs = {"handle_unknown": "ignore", "sparse_output": False}
    if max_categories is not None:
        kwargs["max_categories"] = max_categories
    return OneHotEncoder(**kwargs)


def _categorical_pipeline(max_categories: int | None = None) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _one_hot(max_categories)),
        ]
    )


def build_pipeline() -> Pipeline:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", _categorical_pipeline(), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("prepare", PrepareColumns()),
            ("preprocess", preprocessor),
            ("model", Ridge(alpha=1.0)),
        ]
    )


def _env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(
            f"Не задана переменная окружения {name}. "
            "Скопируйте .env.example в .env и заполните её."
        )
    return value


def resolve_bucket_and_key() -> tuple[str, str]:
    uri = os.environ.get("S3_URI", "").strip()
    if uri:
        if not uri.startswith("s3://"):
            raise RuntimeError("S3_URI должен начинаться с s3://")
        bucket, separator, key = uri[5:].partition("/")
        if not bucket or not separator or not key:
            raise RuntimeError("S3_URI должен иметь вид s3://bucket/path/file.csv")
        return bucket, key
    return _env("S3_BUCKET"), _env("S3_KEY")


def s3_client():
    endpoint = os.environ.get("S3_ENDPOINT_URL", "").strip() or None
    client_kwargs = {
        "aws_access_key_id": _env("AWS_ACCESS_KEY_ID"),
        "aws_secret_access_key": _env("AWS_SECRET_ACCESS_KEY"),
        "region_name": os.environ.get("AWS_DEFAULT_REGION", "us-east-1").strip()
        or "us-east-1",
    }
    if endpoint:
        client_kwargs["endpoint_url"] = endpoint
        client_kwargs["config"] = Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
        )
    return boto3.client("s3", **client_kwargs)


def load_from_s3() -> pd.DataFrame:
    bucket, key = resolve_bucket_and_key()
    response = s3_client().get_object(Bucket=bucket, Key=key)
    return pd.read_csv(io.BytesIO(response["Body"].read()))


def select_snapshot(frame: pd.DataFrame, snapshot_date: str) -> pd.DataFrame:
    listed = frame["snapshot_date"].astype(str).str.slice(0, 10)
    part = frame.loc[listed.eq(snapshot_date)].copy()
    if part.empty:
        raise RuntimeError(f"Нет строк за {snapshot_date}")
    return part.reset_index(drop=True)


def features_and_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    missing = [column for column in FEATURE_COLUMNS + [TARGET] if column not in frame.columns]
    if missing:
        raise RuntimeError(f"В данных нет колонок: {', '.join(missing)}")
    features = frame.loc[:, FEATURE_COLUMNS].copy()
    target = frame[TARGET].astype(float)
    return features, target


def save_pipeline(pipeline: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(pipeline, file)


def load_pipeline(path: Path) -> Pipeline:
    with path.open("rb") as file:
        return pickle.load(file)