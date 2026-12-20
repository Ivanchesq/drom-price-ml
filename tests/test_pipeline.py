import numpy as np

from src.preprocessing import build_pipeline, features_and_target, load_pipeline, save_pipeline, select_snapshot
from tests.test_data import sample_frame


def fitted_pipeline():
    train = select_snapshot(sample_frame(), "2026-03-21")
    features, target = features_and_target(train)
    pipeline = build_pipeline()
    pipeline.fit(features, target)
    return pipeline, features


def test_pipeline_transforms_rows_and_returns_one_prediction_per_row():
    pipeline, features = fitted_pipeline()
    prepared = pipeline.named_steps["prepare"].transform(features)
    transformed = pipeline.named_steps["preprocess"].transform(prepared)
    predicted = pipeline.predict(features)

    assert transformed.shape[0] == len(features)
    assert transformed.shape[1] > features.shape[1]
    assert len(predicted) == len(features)
    assert np.isfinite(predicted).all()


def test_saved_pipeline_predictions_match(tmp_path):
    pipeline, features = fitted_pipeline()
    model_path = tmp_path / "model.pkl"
    save_pipeline(pipeline, model_path)
    loaded = load_pipeline(model_path)
    assert np.allclose(loaded.predict(features), pipeline.predict(features))