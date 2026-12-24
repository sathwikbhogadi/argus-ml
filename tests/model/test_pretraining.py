import numpy as np
import pytest

from argus.config import Experiment
from argus.training import labeled_subset


def test_limited_labels_preserve_both_classes_and_leave_unknown_out():
    y = np.array([0] * 10 + [1] * 10 + [-1] * 10)
    eligible = y >= 0
    selected = labeled_subset(y, eligible, 0.2, 17)
    assert selected.sum() == 4
    assert y[selected].sum() == 2
    assert not (selected & ~eligible).any()
    np.testing.assert_array_equal(selected, labeled_subset(y, eligible, 0.2, 17))


def test_masked_pretraining_uses_train_graphs_and_changes_encoder(raw):
    torch = pytest.importorskip("torch")
    from argus.data.adapters.elliptic import load
    from argus.models.graph_models import fit

    dataset = load(raw, fixture=True)
    x, _ = dataset.inputs("prospective", "snapshot_degree")
    observed = dataset.steps <= 30
    labels = labeled_subset(dataset.labels, dataset.masks("prospective")["train"], 0.1, 17)
    config = Experiment(model="gcn", fixture=True, epochs=1, pretrain_epochs=1,
                        feature_view="snapshot_degree", graph_backend="native", supervised_fraction=0.1)
    model, _, history = fit(config, dataset, x, observed, labels)
    changed = x.copy()
    changed[~observed] = 5e5
    repeated, _, repeated_history = fit(config, dataset, changed, observed, labels)
    assert history[0]["phase"] == "masked_feature_pretraining"
    assert len(history) == 2
    assert history == repeated_history
    for first, second in zip(model.parameters(), repeated.parameters()):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
