import numpy as np
import pytest

from argus.config import Experiment
from argus.data.adapters.elliptic import load


@pytest.mark.parametrize("kind", ["gcn", "sage", "gat", "temporal", "fusion"])
@pytest.mark.parametrize("backend", ["native", "pyg"])
def test_graph_training_checkpoint_and_causality(raw, tmp_path, kind, backend):
    torch = pytest.importorskip("torch")
    if backend == "pyg":
        pytest.importorskip("torch_geometric")
    from argus.models.graph_models import SnapshotNetwork, fit, score

    data = load(raw, fixture=True)
    x, _ = data.inputs("prospective")
    cfg = Experiment(model=kind, fixture=True, epochs=1, graph_backend=backend)
    model, scaler, history = fit(cfg, data, x, data.steps <= 30,
                                 data.masks("prospective")["train"])
    assert len(history) == 1
    assert any(parameter.grad is not None for parameter in model.parameters())
    scores, _ = score(model, scaler, cfg, data, x, cutoff=34)
    assert np.isfinite(scores[data.steps <= 34]).all()
    assert np.isnan(scores[data.steps > 34]).all()
    changed = x.copy()
    changed[data.steps > 34] = 1e6
    reloaded = SnapshotNetwork(kind, 1, 32, backend)
    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    reloaded.load_state_dict(torch.load(path, weights_only=True))
    changed_scores, _ = score(reloaded, scaler, cfg, data, changed)
    np.testing.assert_allclose(scores[data.steps <= 34], changed_scores[data.steps <= 34], atol=1e-6)
