import struct

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from api.ibm_batches import report_pdf
from api.main import create_app
from argus.data.adapters import ibm_aml
from argus.data.adapters.t_graph import ARRAY_MAGIC, StaticGraph, sample, tensor
from argus.ibm_scoring import atomic_json
from scripts.benchmark_t_graph_phase2 import splits
from scripts.acquire_phase2 import extract_member


def test_acquisition_rejects_repeated_exact_member(tmp_path):
    from zipfile import ZipFile

    source = tmp_path / "release.zip"
    with ZipFile(source, "w") as archive:
        archive.writestr("tfinance", b"correct")
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("tfinance", b"changed")
    with ZipFile(source) as archive, pytest.raises(ValueError, match="exactly one"):
        extract_member(archive, "tfinance", tmp_path / "unpacked", 7)
    assert not (tmp_path / "unpacked").exists()


def test_static_tensor_rejects_malformed_headers_and_degree_sampler_respects_rows(tmp_path):
    source = tmp_path / "data"
    source.write_bytes(struct.pack("<QQiiiBBHQQqq", ARRAY_MAGIC, 0, 1, 0, 1, 0, 64,
                                   1, 2, 16, 7, 9))
    assert tensor(source, 0, (2,), "<i8").tolist() == [7, 9]
    with pytest.raises(ValueError, match="tensor header"):
        tensor(source, 0, (4,), "<i8")
    graph = StaticGraph(np.zeros((3, 1)), np.array([0, 0, 1]), np.array([0, 2, 2, 3]),
                        np.array([1, 2, 0]))
    nodes, receivers = sample(graph, np.array([0, 1, 2]), 7, np.random.default_rng(17))
    assert receivers.tolist() == [0]*7 + [2]*7
    assert set(nodes[:7]) <= {1, 2}
    assert set(nodes[7:]) == {0}


def test_static_split_is_reproducible_and_disjoint():
    labels = np.tile([0, 0, 0, 1], 25)
    baseline = splits(labels)
    np.testing.assert_array_equal(np.sort(np.concatenate(baseline)), np.arange(100))
    assert [labels[part].sum() for part in baseline] == [15, 5, 5]
    for actual, expected in zip(splits(labels), baseline):
        np.testing.assert_array_equal(actual, expected)


def test_parquet_batch_scoring_progress_reports_and_feedback(tmp_path):
    directory = tmp_path / "model"
    directory.mkdir()
    atomic_json(directory/"logistic-local-17.json", {
        "id": "logistic-local-17", "feature_indices": [0, 1, 4],
        "weights": [0.2, 0.1, 0.0], "bias": -0.5, "probability_slope": 1.0,
        "probability_bias": -0.2, "threshold": -4.0, "calibrated": True,
    })
    path = tmp_path/"transactions.parquet"
    pq.write_table(pa.table({
        "timestamp": pa.array([60, 120, 120], type=pa.timestamp("s")),
        "from_bank": ["a", "a", "a"], "from_account": ["1", "1", "1"],
        "to_bank": ["b", "b", "b"], "to_account": ["2", "2", "2"],
        "received": [10., 11., 12.], "receiving_currency": ["USD"]*3,
        "paid": [10., 11., 12.], "payment_currency": ["USD"]*3,
        "payment_format": ["test"]*3, "label": pa.array([0, 1, 0], type=pa.int8()),
    }), path)
    with TestClient(create_app(db_path=tmp_path/"state.sqlite", ibm_model_dir=directory,
                               token="test")) as client:
        headers = {"Authorization": "Bearer test"}
        assert client.get("/batch/models").status_code == 401
        assert len(client.get("/batch/models", headers=headers).json()) == 1
        media = {**headers, "Content-Type": "application/vnd.apache.parquet"}
        assert client.post("/datasets/imports", headers=media, content=b"bad").status_code == 422
        added = client.post("/datasets/imports", headers=media, content=path.read_bytes())
        assert added.status_code == 201, added.text
        batch = client.post("/batch/jobs", headers=headers, json={
            "dataset_id": added.json()["import_id"], "model_id": "logistic-local-17"})
        assert batch.status_code == 202, batch.text
        href = "/batch/jobs/"+batch.json()["id"]
        result = client.get(href, headers=headers).json()
        assert result["state"] == "completed" and result["flagged"] == 3
        assert result["review_queue"][0]["row"] == 3
        assert len(result["review_queue"][0]["contributions"]) == 3
        assert "raw_model_score" in client.get(href+"/results.csv", headers=headers).text
        assert client.get(href+"/report.pdf", headers=headers).content.startswith(b"%PDF-1.4")
        graph = client.get(href+"/graph/3", headers=headers).json()
        assert [edge["row"] for edge in graph["edges"]] == [3, 1]
        assert graph["edges"][0]["case_transaction"] and len(graph["nodes"]) == 2
        assert all(node["risk"] is None for node in graph["nodes"])
        assert client.get(href+"/graph/99", headers=headers).status_code == 404
        feedback = client.post(href+"/reviews", headers=headers,
                               json={"row": 3, "disposition": "unconfirmed"})
        assert feedback.status_code == 200
        assert feedback.json()["disposition"] == "unconfirmed"
        invalid = client.post(href+"/reviews", headers=headers,
                              json={"row": 9, "disposition": "reviewed"})
        assert invalid.status_code == 404
    table, _ = ibm_aml.load(path)
    features, _, _ = ibm_aml.arrays(table)
    np.testing.assert_allclose(features[:, 2], np.log1p([0, 1, 1]))


def test_report_structure_escapes_pdf_metacharacters():
    document = report_pdf(["A (B)\\ C"])
    assert b'A ' + bytes([92]) + b'(B' + bytes([92]) + b')' + bytes([92, 92]) + b' C' in document
    xref = int(document.split(b"startxref\n")[1].splitlines()[0])
    assert document[xref:].startswith(b"xref\n")

def test_event_history_ignores_same_minute_future_groups_and_other_accounts():
    from scripts.build_ibm_event_history import CHANNELS, HORIZON, features_for

    accounts = np.array([0, 0, 1, 0, 0, 0])
    times = np.array([120, 0, 0, 60, 60, 180])
    values = np.array([7., 5., 99., 3., 9., 400.])
    out = np.empty((len(values), HORIZON, CHANNELS), dtype=np.float32)
    features_for(accounts, times, values, out)
    np.testing.assert_array_equal(out[1:3], 0)
    np.testing.assert_array_equal(out[3], out[4])
    np.testing.assert_allclose(out[0, :, -1], [5., 6.])
    np.testing.assert_allclose(out[0, :, 1], np.log1p([2, 1]))
