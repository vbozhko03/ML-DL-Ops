import json
from pathlib import Path

from fastapi.testclient import TestClient

from app import create_app
from train import build_pipeline, save_model, split_by_snapshot


VALID_PAYLOAD = {
    "latitude": 51.5,
    "longitude": -0.1,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "A",
    "property_type": "Flat",
    "room_type": "Entire home/apt",
}


def _fit_and_save(tmp_path, listings):
    x_train, y_train, _, _ = split_by_snapshot(listings)
    pipe = build_pipeline(n_estimators=5, random_state=42, n_jobs=1)
    pipe.fit(x_train, y_train)
    path = tmp_path / "model.pkl"
    save_model(pipe, path)
    return path


def test_predict(tmp_path, listings):
    path = _fit_and_save(tmp_path, listings)
    client = TestClient(create_app(model_path=path))

    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert "predicted_price" in body
    assert isinstance(body["predicted_price"], (int, float))


def test_predict_validation_error(tmp_path, listings):
    path = _fit_and_save(tmp_path, listings)
    client = TestClient(create_app(model_path=path))

    bad = client.post("/predict", json={})
    assert bad.status_code == 422


def test_health(tmp_path, listings):
    path = _fit_and_save(tmp_path, listings)
    client = TestClient(create_app(model_path=path))

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"