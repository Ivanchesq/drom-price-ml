"""Обучение Pipeline на объявлениях Drom из S3. Запуск: python -m src.train"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from src.preprocessing import (
    build_pipeline,
    features_and_target,
    load_from_s3,
    load_pipeline,
    resolve_bucket_and_key,
    save_pipeline,
)

ROOT = Path(__file__).resolve().parents[1]


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    configure_stdio()
    load_dotenv(ROOT / ".env")
    try:
        bucket, key = resolve_bucket_and_key()
        print(f"source=s3://{bucket}/{key}", flush=True)
        frame = load_from_s3()
    except Exception as exc:
        print(f"Ошибка чтения S3: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    features, target = features_and_target(frame)
    print(f"rows={len(features)} features={features.shape[1]}", flush=True)
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    predicted = pipeline.predict(x_test)
    print(f"mae={mean_absolute_error(y_test, predicted):.4f}", flush=True)
    print(f"rmse={root_mean_squared_error(y_test, predicted):.4f}", flush=True)
    print(f"r2={r2_score(y_test, predicted):.4f}", flush=True)

    model_path = Path(os.environ.get("MODEL_PATH", ROOT / "models" / "model.pkl"))
    save_pipeline(pipeline, model_path)
    loaded = load_pipeline(model_path)
    if not np.allclose(loaded.predict(x_test), pipeline.predict(x_test)):
        raise SystemExit(1)
    print(f"saved={model_path}", flush=True)


if __name__ == "__main__":
    main()