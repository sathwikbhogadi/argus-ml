"""Typed Elliptic++ graph and leakage-bounded wallet observation views."""
from pathlib import Path
from typing import Any

import numpy as np

RELATIONS = {
    "txs_edgelist.csv": ("transaction", "pays", "transaction"),
    "AddrTx_edgelist.csv": ("wallet", "spends_in", "transaction"),
    "TxAddr_edgelist.csv": ("transaction", "credits", "wallet"),
    "AddrAddr_edgelist.csv": ("wallet", "reported_links", "wallet"),
}
FANOUT = 8
ABSENT_STEP = 50


def edge_steps(name: str, edges: np.ndarray, steps: np.ndarray) -> np.ndarray | None:
    if name == "AddrTx_edgelist.csv":
        return steps[edges[1]]
    if name == "TxAddr_edgelist.csv":
        return steps[edges[0]]
    if name == "txs_edgelist.csv":
        return np.maximum(steps[edges[0]], steps[edges[1]])
    return None


def snapshot(data: dict[str, Any], cutoff: int):
    """Materialize PyG relations known by the end of a snapshot."""
    import torch
    from torch_geometric.data import HeteroData

    if not 1 <= cutoff <= 49:
        raise ValueError("Cutoff must be a release snapshot")
    steps = data["transaction_steps"]
    visible_tx = np.flatnonzero(steps <= cutoff)
    first = wallet_first(data)
    visible_wallet = np.flatnonzero(first <= cutoff)
    result = HeteroData()
    for kind, rows in (("wallet", visible_wallet), ("transaction", visible_tx)):
        result[kind].num_nodes = len(rows)
        result[kind].global_id = torch.from_numpy(rows)
    for name, edges in data["relationships"].items():
        times = edge_steps(name, edges, steps)
        if times is None:
            continue
        relation = RELATIONS[name]
        selected = edges[:, times <= cutoff]
        left = visible_wallet if relation[0] == "wallet" else visible_tx
        right = visible_wallet if relation[2] == "wallet" else visible_tx
        result[relation].edge_index = torch.from_numpy(np.stack((
            np.searchsorted(left, selected[0]), np.searchsorted(right, selected[1]))))
        result[relation].observed_step = torch.from_numpy(times[times <= cutoff])
    return result


def wallet_first(data):
    first = np.full(len(data["wallet_ids"]), ABSENT_STEP, dtype=np.int16)
    tx = data["transaction_steps"]
    outgoing = data["relationships"]["AddrTx_edgelist.csv"]
    incoming = data["relationships"]["TxAddr_edgelist.csv"]
    np.minimum.at(first, outgoing[0], tx[outgoing[1]])
    np.minimum.at(first, incoming[1], tx[incoming[0]])
    return first


def features(data):
    """Score each wallet at the end of the snapshot after its first incident transaction."""
    steps = data["transaction_steps"]
    first = wallet_first(data)
    cutoff = first + 1
    can_score = cutoff <= 49
    n, n_tx = len(first), len(steps)
    types = (data["relationships"]["AddrTx_edgelist.csv"],
             data["relationships"]["TxAddr_edgelist.csv"][::-1])
    samples = np.full((n, 2, FANOUT), n_tx, dtype=np.int32)
    history = np.zeros((n, 2, 2), dtype=np.float32)
    tx_context = np.zeros((n_tx + 1, 3), dtype=np.float32)
    tx_context[:n_tx, 2] = 1
    for role, (wallets, tx) in enumerate(types):
        observed = steps[tx]
        allowed = can_score[wallets] & (observed >= first[wallets]) & (observed <= cutoff[wallets])
        # Only relation degrees of the transaction itself at its release snapshot.
        tx_context[:n_tx, role] = np.log1p(np.bincount(tx, minlength=n_tx))
        wallets, tx, observed = wallets[allowed], tx[allowed], observed[allowed]
        np.add.at(history[:, :, role], (wallets, observed - first[wallets]), 1)
        order = np.lexsort((tx, -observed, wallets))
        wallets, tx = wallets[order], tx[order]
        positions = np.arange(len(wallets))
        begins = np.maximum.accumulate(np.where(np.r_[True, wallets[1:] != wallets[:-1]], positions, 0)) if len(wallets) else positions
        ranks = positions - begins
        take = ranks < FANOUT
        samples[wallets[take], role, ranks[take]] = tx[take]
    return cutoff, np.log1p(history.sum(axis=1)), np.log1p(history), tx_context, samples


def processed(root: Path, name: str):
    return np.load(root / (name + ".npy"), mmap_mode="r", allow_pickle=False)
