import json

import pyarrow.parquet as pq

from argus.config import Experiment
from argus.training import train


def test_trained_checkpoint_and_holdout_artifacts(raw, tmp_path):
    cfg = Experiment(raw=str(raw), results=str(tmp_path / "runs"), fixture=True)
    run = train(cfg)
    assert (run / "model.joblib").stat().st_size > 0
    assert "test" not in json.loads((run / "metrics.json").read_text())
    assert max(pq.read_table(run / "predictions.parquet")["step"].to_pylist()) == 34
    final = train(cfg, final=True)
    assert final != run
    assert "test" in json.loads((final / "metrics.json").read_text())
    assert max(pq.read_table(final / "predictions.parquet")["step"].to_pylist()) == 49
