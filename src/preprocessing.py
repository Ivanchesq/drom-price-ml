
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
LISTED_AT = "listed_at"
LISTING_YEAR = "2025"

MIN_PRICE = 50_000
MAX_PRICE = 20_000_000
MIN_YEAR = 1980
MAX_YEAR = 2026
MAX_MILEAGE = 1_000_000

RENAME = {
    "Название машины": "car_name",
    "Год": "year",
    "Дата размещения объявления": "listed_at",
    "Цена": "price",
    "Объем двигателя": "engine_volume",
    "Тип двигателя": "engine_type",
    "Мощность": "power",
    "Коробка передач": "transmission",
    "Привод": "drive",
    "Пробег": "mileage",
    "Руль": "wheel",
    "Цвет": "color",
    "Тип кузова": "body_type",
    "Макро-регион": "macro_region",
}

NUMERIC_FEATURES = ["year", "engine_volume", "power", "mileage"]
CAR_NAME_FEATURES = ["car_name"]
BODY_FEATURES = ["body_type"]
CATEGORICAL_FEATURES = [
    "engine_type",
    "transmission",
    "drive",
    "wheel",
    "color",
    "macro_region",
]
FEATURE_COLUMNS = (
    NUMERIC_FEATURES + CAR_NAME_FEATURES + BODY_FEATURES + CATEGORICAL_FEATURES
)

class PrepareColumns(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for column in NUMERIC_FEATURES:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        for column in CAR_NAME_FEATURES + BODY_FEATURES + CATEGORICAL_FEATURES:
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
            ("car", _categorical_pipeline(max_categories=40), CAR_NAME_FEATURES),
            ("body", _categorical_pipeline(max_categories=25), BODY_FEATURES),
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
    frame = pd.read_csv(io.BytesIO(response["Body"].read()))
    return rename_columns(frame)


def rename_columns(frame: pd.DataFrame) -> pd.DataFrame:
    present = {source: target for source, target in RENAME.items() if source in frame.columns}
    return frame.rename(columns=present)


def clean_listings(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    if LISTED_AT not in data.columns or TARGET not in data.columns:
        missing = [name for name in (LISTED_AT, TARGET) if name not in data.columns]
        raise RuntimeError(f"В данных нет колонок: {', '.join(missing)}")

    listed = data[LISTED_AT].astype(str).str.strip()
    data = data.loc[listed.str.startswith(LISTING_YEAR)].copy()

    price = pd.to_numeric(data[TARGET], errors="coerce")
    year = pd.to_numeric(data["year"], errors="coerce") if "year" in data.columns else None
    keep = price.between(MIN_PRICE, MAX_PRICE)
    if year is not None:
        keep = keep & (year.isna() | year.between(MIN_YEAR, MAX_YEAR))
    if "mileage" in data.columns:
        mileage = pd.to_numeric(data["mileage"], errors="coerce")
        keep = keep & (mileage.isna() | mileage.between(0, MAX_MILEAGE))
    data = data.loc[keep].copy()
    data[TARGET] = price.loc[data.index]
    return data.reset_index(drop=True)


def features_and_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    cleaned = clean_listings(frame)
    missing = [column for column in FEATURE_COLUMNS if column not in cleaned.columns]
    if missing:
        raise RuntimeError(f"В данных нет колонок: {', '.join(missing)}")
    features = cleaned.loc[:, FEATURE_COLUMNS].copy()
    target = cleaned[TARGET].astype(float)
    return features, target


def save_pipeline(pipeline: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(pipeline, file)


def load_pipeline(path: Path) -> Pipeline:
    with path.open("rb") as file:
        return pickle.load(file)