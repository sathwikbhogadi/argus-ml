from dataclasses import replace

import numpy as np
import pytest

from argus.data.adapters.elliptic import load
from argus.graph import Snapshot


def test_snapshot_degree_view_is_local_to_each_observation(raw):
    dataset = load(raw, fixture=True)
    original, names = dataset.inputs("prospective", "snapshot_degree")
    changed = dataset.edges.copy()
    future = dataset.steps[changed[0]] > 34
    changed[:, future] = changed[::-1, future]
    perturbed, _ = replace(dataset, edges=changed).inputs("prospective", "snapshot_degree")
    np.testing.assert_array_equal(original[dataset.steps <= 34], perturbed[dataset.steps <= 34])
    assert names == ["step", "log_in_degree", "log_out_degree"]


def test_incoming_edge_cap_is_repeatable_and_preserves_orientation():
    pytest.importorskip("torch")
    from argus.models.graph_models import bounded_edges

    edges = np.array([[0, 1, 2, 3, 4, 4], [5, 5, 5, 5, 5, 3]])
    snapshot = Snapshot(4, np.arange(6), edges)
    sampled = bounded_edges(snapshot, cap=2, seed=17)
    np.testing.assert_array_equal(sampled, bounded_edges(snapshot, cap=2, seed=17))
    assert np.bincount(sampled[1], minlength=6).max() == 2
    assert set(map(tuple, sampled.T)).issubset(set(map(tuple, edges.T)))
