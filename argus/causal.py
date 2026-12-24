"""Features available at a completed directed observation window."""

import numpy as np
from scipy.sparse import csr_matrix

TOPOLOGY_NAMES = (
    "log_in_degree", "log_out_degree", "reciprocal_degree_fraction",
    "log_predecessor_mean_in_degree", "log_successor_mean_out_degree",
    "log_predecessor_mean_out_degree", "log_successor_mean_in_degree",
    "log_two_step_in_walks", "log_two_step_out_walks",
)


def topology(size: int, edges: np.ndarray) -> np.ndarray:
    """Directed neighborhood summaries, using only the caller's visible graph."""
    source, target = edges
    matrix = csr_matrix((np.ones(len(source)), (source, target)), shape=(size, size))
    incoming = np.bincount(target, minlength=size).astype(float)
    outgoing = np.bincount(source, minlength=size).astype(float)
    transpose = matrix.T
    reciprocals = np.asarray(matrix.multiply(transpose).sum(axis=1)).ravel()
    return np.column_stack((
        np.log1p(incoming), np.log1p(outgoing),
        reciprocals / np.maximum(outgoing, 1),
        np.log1p((transpose @ incoming) / np.maximum(incoming, 1)),
        np.log1p((matrix @ outgoing) / np.maximum(outgoing, 1)),
        np.log1p((transpose @ outgoing) / np.maximum(incoming, 1)),
        np.log1p((matrix @ incoming) / np.maximum(outgoing, 1)),
        np.log1p(transpose @ incoming), np.log1p(matrix @ outgoing),
    )).astype(np.float32)
