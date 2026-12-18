import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SERVICE_DIR = os.path.join(ROOT_DIR, "service")
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, SERVICE_DIR)

import app as flask_app
import predict as prediction_models
import llm as llm_client


@pytest.fixture()
def client(tmp_path, monkeypatch):
    test_db = str(tmp_path / "test_predictions.db")
    monkeypatch.setattr(flask_app, "DB_PATH", test_db)
    flask_app.tokens.clear()
    flask_app.tokens[flask_app.APP_TOKEN] = "user1"
    flask_app.init_db()

    X_dummy = pd.DataFrame(
        [
            [35.0, 9, 1, 0, 0, True, False],
            [54.0, 12, 0, 1, 0, False, False],
            [78.0, 17, 0, 0, 1, False, True],
            [42.0, 5, 1, 0, 0, False, True],
        ],
        columns=prediction_models.FEATURES,
    )
    y_dummy = np.array([9_500_000, 14_200_000, 21_000_000, 11_000_000])
    reg = Ridge(alpha=1.0).fit(X_dummy, y_dummy)

    def test_predictor(X):
        df = pd.DataFrame(X, columns=prediction_models.FEATURES)
        return reg.predict(df)

    flask_app.app.config["predictor"] = test_predictor
    flask_app.app.config["model_name"] = "ci_ridge_model"
    flask_app.app.config["TESTING"] = True

    with flask_app.app.test_client() as test_client:
        yield test_client


def test_baseline_predictor_contract():
    predictor = prediction_models.get_predictor("baseline_const")
    sample_X = [
        [50.1, 9, 0, 0, 1, False, False],
        [88.0, 21, 0, 0, 1, False, True],
    ]
    preds = predictor(sample_X)
    assert len(preds) == 2
    assert all(p > 0 and np.isfinite(p) for p in preds)


def test_api_predict_and_sqlite_logging(client):
    payload = {"area": 56.0, "total_floors": 9, "rooms": 2, "floor": 5}

    resp_unauth = client.post("/api/numbers", json=payload)
    assert resp_unauth.status_code == 401

    resp = client.post(
        "/api/numbers",
        json=payload,
        headers={"Authorization": f"Bearer {flask_app.APP_TOKEN}"},
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "success"
    assert isinstance(body["data"], int)
    assert 1_000_000 < body["data"] < 100_000_000

    records, stats = flask_app.get_dashboard_data(limit=10)
    assert stats["total"] == 1
    assert stats["ok_count"] == 1
    first_record = next(iter(records))
    assert first_record["raw_input"]["area"] == 56.0

    dash_resp = client.get("/dashboard")
    assert dash_resp.status_code == 200
    assert "ci_ridge_model" in dash_resp.get_data(as_text=True)


def test_api_comment_with_mocked_ollama(client, monkeypatch):
    monkeypatch.setattr(
        llm_client, "generate_comment",
        lambda features, price: "Тестовый комментарий Qwen про цену."
    )
    resp = client.post(
        "/api/comment",
        json={"price": 10_000_000, "features": {"total_meters": 56.0, "floors_count": 9}},
        headers={"Authorization": f"Bearer {flask_app.APP_TOKEN}"},
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "success"
    assert "Qwen" in body["data"]