import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from argus.elliptic_plus_graph import features, snapshot
from argus.ibm_registry import Registry, probabilities


def test_elliptic_plus_cutoff_blocks_future_neighbors_and_unstamped_relation():
    data = {"wallet_ids": np.array(["a", "b", "c"], dtype=object),
            "transaction_steps": np.array([1, 2, 4]),
            "relationships": {
                "AddrTx_edgelist.csv": np.array([[0, 0, 0], [0, 1, 2]]),
                "TxAddr_edgelist.csv": np.array([[0, 1], [1, 2]]),
                "txs_edgelist.csv": np.array([[0, 1], [1, 2]]),
                "AddrAddr_edgelist.csv": np.array([[0], [2]]),
            }}
    cutoff, counts, history, context, neighbors = features(data)
    assert cutoff.tolist() == [2, 2, 3]
    np.testing.assert_allclose(counts[0], [np.log(3), 0])
    np.testing.assert_allclose(history[0, :, 0], [np.log(2), np.log(2)])
    assert set(neighbors[0, 0]) == {0, 1, len(context) - 1}
    graph = snapshot(data, 2)
    assert graph.validate()
    assert graph["wallet"].num_nodes == 3 and graph["transaction"].num_nodes == 2
    assert ("wallet", "reported_links", "wallet") not in graph.edge_types
    assert graph["transaction", "pays", "transaction"].num_edges == 1


def test_registry_reload_reject_and_rollback(tmp_path):
    db = tmp_path/"registry.sqlite"
    initial = {"coef": [0.2], "intercept": -0.4, "mean": [1.0], "scale": [1.5], "threshold": 0.6}
    candidate = {**initial, "coef": [0.3]}
    registry = Registry(db)
    older = registry.initialize(initial)
    bad = {"recent_before": 0.3, "recent_candidate": 0.4, "historical_before": 0.5,
           "historical_candidate": 0.49, "historical_floor": 0.5}
    assert not registry.promote(older, candidate, **bad)
    assert registry.active()[0] == older
    assert registry.promote(older, candidate, **{**bad, "historical_candidate": 0.51})
    newer = Registry(db).active()[0]
    with pytest.raises(RuntimeError, match="active model changed"):
        Registry(db).promote(older, candidate, **bad)
    assert Registry(db).rollback(newer) == older
    _, restored = Registry(db).active()
    np.testing.assert_array_equal(probabilities(initial, np.array([[2.0]])),
                                  probabilities(restored, np.array([[2.0]])))
    with pytest.raises(RuntimeError, match="previous version"):
        registry.rollback(older)


def test_wallet_investigation_uses_readonly_artifact_and_access_control(tmp_path):
    path = tmp_path/"wallets.sqlite"
    address = "123456789ABCDERFGHI"
    db = sqlite3.connect(path)
    with db:
        db.executescript("""
            CREATE TABLE models (id TEXT, calibrated INTEGER);
            CREATE TABLE wallets (address TEXT, wallet_row INTEGER, snapshot INTEGER, evidence TEXT);
            CREATE TABLE predictions (model TEXT, wallet_row INTEGER, risk REAL, entropy REAL, review INTEGER);
            INSERT INTO models VALUES ('temporal-sage-17', 1);
            INSERT INTO predictions VALUES ('temporal-sage-17', 0, 0.145, 0.4, 1);
        """)
        db.execute("INSERT INTO wallets VALUES (?, 0, 40, '[]')", (address,))
    db.close()
    with TestClient(create_app(db_path=tmp_path/"state.sqlite", wallet_db=path, token="test")) as client:
        url = "/wallets/" + address
        headers = {"Authorization": "Bearer test"}
        assert client.get(url).status_code == 401
        assert client.get("/wallet-models", headers=headers).json()[0]["calibrated"]
        response = client.get(url, headers=headers)
        assert response.status_code == 200
        assert response.json()["risk"] == 0.145 and response.json()["snapshot"] == 40
        assert client.get(url + "?model=invalid", headers=headers).status_code == 422
        assert client.get("/wallets/" + ("x"*15), headers=headers).status_code == 404
