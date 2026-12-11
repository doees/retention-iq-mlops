from fastapi.testclient import TestClient

from api.main import app
from src.train_uplift import load_or_train_bundle


def test_uplift_bundle_quality_gates():
    bundle, baseline_df = load_or_train_bundle()
    eval_data = bundle["evaluation"]
    champ = eval_data["champion_model"]
    qini = eval_data["learners"][champ]["qini_coefficient"]

    assert len(baseline_df) >= 200
    assert qini > 0.0
    assert len(bundle["feature_names"]) == 11


def test_fastapi_endpoints_end_to_end():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        m = client.get("/metrics/evaluation")
        assert m.status_code == 200
        assert "learners" in m.json()

        pred = client.post(
            "/predict-uplift",
            json={
                "customer": {
                    "recency": 3,
                    "history": 350.0,
                    "mens": 1,
                    "womens": 0,
                    "zip_code": "Urban",
                    "newbie": 0,
                    "channel": "Web",
                }
            },
        )
        assert pred.status_code == 200
        body = pred.json()
        assert 0.0 <= body["p_control"] <= 1.0
        assert 0.0 <= body["p_treatment"] <= 1.0
        assert body["segment"] in {"Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog"}
        assert len(body["shap_drivers"]) == 11

        batch = client.post(
            "/predict-batch",
            json={
                "customers": [
                    {
                        "recency": 3,
                        "history": 350.0,
                        "mens": 1,
                        "womens": 0,
                        "zip_code": "Urban",
                        "newbie": 0,
                        "channel": "Web",
                    },
                    {
                        "recency": 11,
                        "history": 45.0,
                        "mens": 0,
                        "womens": 1,
                        "zip_code": "Rural",
                        "newbie": 1,
                        "channel": "Phone",
                    },
                ]
            },
        )
        assert batch.status_code == 200
        assert batch.json()["count"] == 2

        ab = client.post(
            "/ab-test/analyze",
            json={
                "n_control": 4000,
                "conversions_control": 480,
                "n_treatment": 4020,
                "conversions_treatment": 720,
            },
        )
        assert ab.status_code == 200
        assert ab.json()["verdict"] == "SHIP"

        ss = client.post("/ab-test/sample-size", json={"baseline_rate": 0.12, "mde_relative": 0.15})
        assert ss.status_code == 200
        assert ss.json()["sample_size_per_variant"] > 0

        drift = client.post("/monitor/drift", json={"simulate_intensity": 0.85, "n_rows": 300})
        assert drift.status_code == 200
        assert drift.json()["overall_status"] == "drift_detected"

        # Invalid customer schema -> 422
        bad = client.post(
            "/predict-uplift",
            json={"customer": {"recency": 99, "history": -10.0, "zip_code": "Mars", "channel": "Web"}},
        )
        assert bad.status_code == 422
