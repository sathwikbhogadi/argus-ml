from pathlib import Path

import pytest

from argus.data.fixtures import generate


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    root = tmp_path / "elliptic"
    generate(root)
    return root
