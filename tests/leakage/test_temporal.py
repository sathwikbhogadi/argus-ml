import numpy as np

from argus.config import Experiment
from argus.data.adapters.elliptic import load
from argus.graph import snapshots
from argus.models.baselines import fit


def test_cutoff_and_feature_allowlist(raw):
    data = load(raw, fixture=True)
    for snapshot in snapshots(data, cutoff=30):
        assert snapshot.step <= 30
        assert (data.steps[snapshot.rows[snapshot.edges]] == snapshot.step).all()
    assert data.inputs("prospective")[1] == ["step"]
    assert data.inputs("benchmark")[0].shape[1] == 166
    assert not data.masks("benchmark")["validation"].any()


def test_training_only_preprocessing(raw):
    data = load(raw, fixture=True)
    x, _ = data.inputs("benchmark")
    altered = x.copy()
    altered[data.steps > 30] += 10000
    observed = data.steps <= 30
    labeled = data.masks("prospective")["train"]
    first = fit(Experiment(), x, data.labels, observed, labeled)
    second = fit(Experiment(), altered, data.labels, observed, labeled)
    np.testing.assert_array_equal(first.scaler.mean_, second.scaler.mean_)
    np.testing.assert_allclose(first.score(x[:32]), second.score(x[:32]))
