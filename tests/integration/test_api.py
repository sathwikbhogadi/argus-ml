from fastapi.testclient import TestClient

from api.main import create_app
from argus.config import Experiment
from argus.training import train


def test_missing_checkpoint_and_unavailable_tasks(tmp_path):
    with TestClient(create_app(tmp_path / "no-run", db_path=tmp_path / "empty.sqlite")) as client:
        assert client.get("/health").json() == {"status": "ok", "model_loaded": False}
        assert client.get("/benchmarks").json() is None
        assert client.post("/predict/transaction", json={"transaction_id": "100"}).status_code == 503
        assert client.post("/predict/entity", json={}).status_code == 404
        assert client.post("/predict/subgraph", json={}).status_code == 404


def test_trained_prediction_neighborhood_and_review(raw, tmp_path):
    run = train(Experiment(raw=str(raw), results=str(tmp_path / "runs"), fixture=True), final=True)
    app = create_app(run, db_path=tmp_path / "reviews.sqlite", trust_local_pickle=True, token="test")
    with TestClient(app) as client:
        assert client.get("/datasets").status_code == 401
        client.headers["Authorization"] = "Bearer test"
        prediction = client.post("/predict/transaction", json={"transaction_id": "3501"})
        assert prediction.status_code == 200
        record = prediction.json()
        assert record["fixture"] and record["model_version"] == run.name
        assert 0 <= record["uncertainty"] <= 1
        assert client.get(record["explanation_ref"]).json()["features"][0]["name"] == "step"
        graph = client.get("/graph/neighborhood/3501", params={"limit": 1}).json()
        assert len(graph["edges"]) == 1
        assert client.get("/graph/neighborhood/3501", params={"limit": 61}).status_code == 422
        assert client.post("/predict/batch", json={"transaction_ids": ["3501"] * 33}).status_code == 422
        assert client.post("/predict/transaction", content=b"0" * 16385).status_code == 413
        assert client.post("/predict/transaction", json={"transaction_id": "99999"}).status_code == 404
        response = client.post("/feedback/review", json={
            "transaction_id": "3501", "disposition": "unconfirmed", "note": "fixture review",
        })
        assert response.status_code == 200
        assert client.get("/investigations/3501").json()["reviews"][0]["disposition"] == "unconfirmed"
        overview = client.get("/overview").json()
        activity = overview["activity"]
        assert sum(item["analyzed"] for item in activity) == overview["analyzed_records"]
        assert sum(item["flagged"] for item in activity) == overview["flagged_cases"]
        assert sum(item["flagged"] - item["reviewed"] for item in activity) == overview["review_backlog"]
        assert all(0 <= item["mean_score"] <= 1 for item in activity)
        restricted = client.get("/investigations", params={"first": 35, "last": 35}).json()
        assert all(item["step"] == 35 for item in restricted)
        assert client.get("/investigations", params={"first": 36, "last": 35}).status_code == 422
