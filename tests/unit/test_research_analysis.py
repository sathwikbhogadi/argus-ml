import numpy as np
from sklearn.metrics import average_precision_score

from scripts.analyze_elliptic import weighted_ap


def test_weighted_average_precision_groups_ties_and_ignores_zero_weight():
    labels = np.array([0, 1, 1, 0, 1, 0])
    scores = np.array([0.2, 0.2, 0.5, 0.4, 0.4, 0.3])
    weights = np.array([2, 1, 3, 0, 2, 0])
    expected = average_precision_score(labels, scores, sample_weight=weights)
    np.testing.assert_allclose(weighted_ap(scores, labels, weights), expected)
