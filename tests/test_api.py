import importlib

from fastapi.testclient import TestClient

from src.preprocessing import build_pipeline, features_and_target, save_pipeline, select_snapshot
from tests.test_data import sample_frame


def test_predict_returns_price(tmp_path, monkeypatch):
    train = select_snapshot(sample_frame(), "2026-03-21")
    features, target = features_and_target(train)
    pipeline = build_pipeline()
    pipeline.fit(features, target)
    model_path = tmp_path / "model.pkl"
    save_pipeline(pipeline, model_path)

    monkeypatch.setenv("MODEL_PATH", str(model_path))
    import src.api as api_module

    api_module = importlib.reload(api_module)
    payload = {
        "latitude": 51.5111,
        "longitude": -0.19825,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 4.0,
        "neighbourhood_cleansed": "Hackney",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
    }
    with TestClient(api_module.app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert "price_gbp" in body
    assert isinstance(body["price_gbp"], float)