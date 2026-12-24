from pathlib import Path

import numpy as np
import pytest

from argus.data.adapters.elliptic import FILES, load


def test_schema_labels_and_fingerprint(raw: Path):
    data = load(raw, fixture=True)
    assert data.features.shape == (1568, 166)
    assert len(np.unique(data.ids)) == 1568
    assert data.manifest["version"] == load(raw, fixture=True).manifest["version"]
    masks = data.masks("prospective")
    assert not any(np.any(mask & (data.labels < 0)) for mask in masks.values())
    assert masks["train"].sum() == 810
    assert masks["validation"].sum() == 108
    assert masks["test"].sum() == 405
    with pytest.raises(ValueError, match="marker"):
        load(raw)


@pytest.mark.parametrize("mutation, message", [
    ("100,3500", "crosses"),
    ("100,999999", "unresolved"),
    ("100,101", "Duplicate"),
])
def test_reject_bad_edges(raw, mutation, message):
    with (raw / FILES[2]).open("a") as handle:
        handle.write(mutation + "\n")
    with pytest.raises(ValueError, match=message):
        load(raw, fixture=True)


def test_bad_label(raw):
    path = raw / FILES[1]
    path.write_text(path.read_text().replace("100,unknown", "100,3"), encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected Elliptic label"):
        load(raw, fixture=True)
