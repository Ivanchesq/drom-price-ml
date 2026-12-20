from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing import (  # noqa: E402
    features_and_target,
    load_from_s3,
    load_pipeline,
    select_snapshot,
)

BASELINE_PATH = ROOT / "examples" / "predictions_baseline.csv"
NEW_PATH = ROOT / "examples" / "predictions_new.csv"
MODEL_PATH = ROOT / "models" / "model.pkl"


def export_predictions(frame, snapshot_date: str, path: Path, model) -> None:
    part = select_snapshot(frame, snapshot_date).sample(n=40, random_state=42)
    features, _ = features_and_target(part)
    result = features.copy()
    result.insert(0, "listing_id", part["listing_id"].to_numpy())
    result["predicted_price"] = model.predict(features).round(2)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)
    print(f"saved={path} rows={len(result)}")


def main() -> None:
    load_dotenv(ROOT / ".env")
    if not MODEL_PATH.is_file():
        raise SystemExit("Нет models/model.pkl. Сначала выполните python -m src.train")
    model = load_pipeline(MODEL_PATH)
    frame = load_from_s3()
    export_predictions(frame, "2026-03-21", BASELINE_PATH, model)
    export_predictions(frame, "2026-09-17", NEW_PATH, model)


if __name__ == "__main__":
    main()