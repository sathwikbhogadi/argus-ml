import csv
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from argus.config import Experiment
from argus.data.adapters import dgraph_fin, elliptic_plus, ibm_aml
from argus.data.adapters.elliptic import load
from argus.holdout import ELLIPTIC_FROZEN_VERSION, require_open_holdout
from argus.independent import run
from argus.training import train


def ibm_fixture(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(ibm_aml.HEADER)
        for row in range(60):
            writer.writerow([
                f"2024/01/01 00:{row:02}", "10", "00ABC", "20", "00ABC",
                10 + row, "USD", 20 + row, "USD", "ACH", row % 2,
            ])


def test_ibm_chronological_fixture(tmp_path):
    path = tmp_path / "transactions.csv"
    ibm_fixture(path)
    table, manifest = ibm_aml.load(path)
    x, y, times = ibm_aml.arrays(table)
    assert x.shape == (60, 5)
    assert y.sum() == 30
    np.testing.assert_allclose(x[:, 2], np.log1p(np.arange(60)), rtol=1e-6)
    assert np.all(np.diff(times) == 60)
    assert manifest["synthetic"] is True
    result = run("ibm-aml", path, tmp_path / "independent.json", fixture=True)
    assert result["fixture"] and result["partitions"]["test"]["rows"] == 12
    assert result["metrics"]["constant_training_prior"]["ap"] == 0.5


def test_strict_earlier_account_counts():
    actual = ibm_aml.prior_count(np.array([1, 1, 2, 1, 1]), np.array([20, 10, 20, 20, 30]))
    assert actual.tolist() == [1, 0, 0, 1, 3]


def test_dgraph_official_split_semantics(tmp_path):
    path = tmp_path / "dgraphfin.npz"
    spec = {
        "x": np.tile(np.arange(17), (8, 1)),
        "y": np.array([0, 1, 0, 1, 0, 1, 2, 3]),
        "edge_index": np.asarray([[0, 7], [6, 1]]),
        "edge_type": np.array([0, 2]),
        "edge_timestamp": np.array([10, 20]),
        "train_mask": np.array([0, 1]),
        "valid_mask": np.array([2, 3]),
        "test_mask": np.array([4, 5]),
    }
    np.savez(path, **spec)
    _, summary = dgraph_fin.load(path)
    assert summary["background"] == [2, 3] and summary["partitions"]["test"]["positives"] == 1
    result = run("dgraph-fin", path, tmp_path / "dgraph-independent.json", fixture=True)
    assert result["fixture"] and result["metrics"]["constant_training_prior"]["ap"] == 0.5
    spec["test_mask"] = np.array([4, 1])
    np.savez(path, **spec)
    with pytest.raises(ValueError, match="overlap"):
        dgraph_fin.load(path)


def test_ellipticplus_matches_transaction_inventory_and_directed_edges(raw, tmp_path):
    parent = load(raw, fixture=True)
    # The production adapter requires a real parent. Override just parent fixture loading.
    shared = parent.edges[:, 0]
    t1, t2 = (int(parent.ids[row]) for row in shared)

    def record_dataset():
        files = {
            "txs_features.csv": f"txId,Time step,amount\n{t1},{parent.steps[shared[0]]},1\n{t2},{parent.steps[shared[1]]},2\n",
            "txs_classes.csv": f"txId,class\n{t1},1\n{t2},2\n",
            "txs_edgelist.csv": f"txId1,txId2\n{t1},{t2}\n",
            "wallets_features.csv": "address,time step,value\nalpha,1,3\nbeta,1,4\n",
            "wallets_classes.csv": "address,class\nalpha,1\nbeta,2\n",
            "AddrAddr_edgelist.csv": "input_address,output_address\nalpha,beta\n",
            "AddrTx_edgelist.csv": f"input_address,txId\nalpha,{t1}\n",
            "TxAddr_edgelist.csv": f"txId,output_address\n{t2},beta\n",
        }
        for name, value in files.items():
            (tmp_path / name).write_text(value, encoding="utf-8")

    record_dataset()
    from unittest.mock import patch

    with patch("argus.data.adapters.elliptic.load", return_value=parent):
        _, manifest = elliptic_plus.load(tmp_path, elliptic_root=raw)
    assert not manifest["independent_of_elliptic"]
    assert manifest["parent_overlap"]["transaction_ids"] == 2
    assert manifest["parent_overlap"]["exact_directed_edges"] == 1


def test_upload_batch_investigation_export(raw, tmp_path):
    dataset = load(raw, fixture=True)
    tx = str(dataset.ids[0])
    config = Experiment(raw=str(raw), results=str(tmp_path / "runs"), fixture=True)
    directory = train(config)
    db = tmp_path / "workflows.sqlite"
    path = tmp_path / "ibm.csv"
    ibm_fixture(path)
    with TestClient(create_app(directory, db_path=db, trust_local_pickle=True, token="local-test")) as client:
        route = "/datasets/imports"
        response = client.post(route, content=path.read_bytes(), headers={"content-type": "text/csv"})
        assert response.status_code == 401
        client.headers.update({"authorization": "Bearer local-test", "content-type": "text/csv"})
        response = client.post(route, content=path.read_bytes())
        assert response.status_code == 201 and response.json()["rows"] == 60
        assert client.post(route, content=b"wrong,header\n1,2\n").status_code == 422
        assert len(client.get(route).json()) == 1
        response = client.post("/predict/batch/csv", content=f"transaction_id\n{tx}\n999999999999\n")
        assert response.status_code == 200
        assert response.json()["predictions"][0]["transaction_id"] == tx
        assert response.json()["rejected"][0]["row"] == 3
        assert client.post("/predict/batch/csv", content=b"transaction_id\n=1+1\n").status_code == 422
        assert client.post("/feedback/review", headers={"content-type": "application/json"},
                           json={"transaction_id": tx, "disposition": "reviewed", "note": "Checked"}).status_code == 200
        report = client.get("/reports/investigations/" + tx)
        assert report.status_code == 200 and "attachment" in report.headers["content-disposition"]
        assert report.json()["reviews"][0]["note"] == "Checked"


def test_release_final_lock():
    with pytest.raises(ValueError, match="frozen"):
        require_open_holdout({"version": ELLIPTIC_FROZEN_VERSION, "fixture": False})
    require_open_holdout({"version": "synthetic_test", "fixture": True})
