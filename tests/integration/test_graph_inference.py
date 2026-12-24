import numpy as np
import pyarrow.parquet as pq
import pytest

from argus.config import Experiment
from argus.inference import Run
from argus.training import train


@pytest.mark.parametrize(("backend", "model", "options"), [
    ("native", "temporal", {}), ("pyg", "temporal", {}),
    ("pyg", "gcn", {"max_incoming_edges": 1}),
    ("pyg", "fusion", {"anomaly_branch": True}),
])
def test_graph_checkpoint_inference_and_evidence(raw, tmp_path, backend, model, options):
    pytest.importorskip("torch")
    if backend == "pyg":
        pytest.importorskip("torch_geometric")
    config = Experiment(
        raw=str(raw), results=str(tmp_path), fixture=True,
        model=model, epochs=1, graph_backend=backend, **options,
    )
    directory = train(config, final=True)
    loaded = Run(directory)
    identifiers = [3501, 3902]
    restored = loaded.predict(identifiers)
    table = pq.read_table(directory / "predictions.parquet")
    expected = dict(zip(table["tx_id"].to_pylist(), table["score"].to_pylist()))
    np.testing.assert_allclose(
        [record["risk_score"] for record in restored],
        [expected[tx] for tx in identifiers], atol=1e-6,
    )
    evidence = loaded.explain(3501)
    assert evidence["method"] == "incident-edge deletion"
    assert evidence["edges"]
    assert all("3501" in (edge["source"], edge["target"]) for edge in evidence["edges"])
    assert np.isfinite([edge["score_change"] for edge in evidence["edges"]]).all()
