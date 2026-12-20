import pandas as pd

from src.preprocessing import FEATURE_COLUMNS, features_and_target, load_from_s3, select_snapshot


def sample_frame() -> pd.DataFrame:
    rows = []
    for index in range(12):
        rows.append(
            {
                "listing_id": index,
                "snapshot_date": "2026-03-21" if index < 8 else "2026-09-17",
                "latitude": 51.5 + index * 0.001,
                "longitude": -0.1,
                "accommodates": 2 + (index % 3),
                "bathrooms": 1.0,
                "bedrooms": None if index == 0 else 1.0,
                "beds": 1.0,
                "minimum_nights": 2.0,
                "neighbourhood_cleansed": "Hackney" if index % 2 == 0 else "Camden",
                "property_type": "Entire rental unit",
                "room_type": "Entire home/apt" if index % 2 == 0 else "Private room",
                "price": 100.0 + index * 10,
            }
        )
    return pd.DataFrame(rows)


def test_load_from_s3_reads_small_csv_without_network(monkeypatch):
    payload = sample_frame().to_csv(index=False).encode("utf-8")

    class Body:
        def read(self):
            return payload

    class Client:
        def get_object(self, Bucket, Key):
            assert Bucket == "mlops26-course-bucket"
            assert Key == "prepared/listings.csv"
            return {"Body": Body()}

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("S3_BUCKET", "mlops26-course-bucket")
    monkeypatch.setenv("S3_KEY", "prepared/listings.csv")
    monkeypatch.setattr("src.preprocessing.s3_client", lambda: Client())

    frame = load_from_s3()
    assert frame.shape == (12, 13)
    assert list(frame["listing_id"]) == list(range(12))


def test_select_snapshot_keeps_only_requested_date():
    selected = select_snapshot(sample_frame(), "2026-03-21")
    assert len(selected) == 8
    assert set(selected["snapshot_date"]) == {"2026-03-21"}


def test_features_and_target_keeps_model_columns():
    features, target = features_and_target(sample_frame())
    assert list(features.columns) == FEATURE_COLUMNS
    assert "listing_id" not in features.columns
    assert "snapshot_date" not in features.columns
    assert len(target) == 12
    assert target.iloc[0] == 100.0