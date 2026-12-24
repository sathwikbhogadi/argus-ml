"""Deterministic synthetic CSVs for integration tests and local workflow checks."""

import csv
from pathlib import Path

import numpy as np

from argus.data.adapters.elliptic import FILES


def generate(root: Path, seed: int = 17) -> None:
    root.mkdir(parents=True, exist_ok=False)
    (root / "ARGUS_SYNTHETIC_FIXTURE").touch(exist_ok=False)
    rng = np.random.default_rng(seed)
    with (
        (root / FILES[0]).open("x", newline="") as features,
        (root / FILES[1]).open("x", newline="") as labels,
        (root / FILES[2]).open("x", newline="") as edges,
    ):
        x, y, e = (csv.writer(stream) for stream in (features, labels, edges))
        y.writerow(["txId", "class"])
        e.writerow(["txId1", "txId2"])
        for step in range(1, 50):
            base = step * 100
            for index in range(32):
                unknown = index % 7 == 0
                positive = index % (5 if step < 35 else 4) == 1
                transaction = base + index
                values = rng.normal(size=165)
                values[0] += 2.0 * positive
                x.writerow([transaction, step, *np.round(values, 5)])
                y.writerow([transaction, "unknown" if unknown else "1" if positive else "2"])
                if index:
                    e.writerow([base + index - 1, transaction])
                if positive and index > 2:
                    e.writerow([base + index - 2, transaction])
