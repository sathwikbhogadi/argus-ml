import pytest

from argus.config import HARDWARE, Experiment


def test_profiles_and_invalid_values():
    assert set(HARDWARE) == {"cpu_smoke", "gpu_6gb", "gpu_8gb", "gpu_server"}
    with pytest.raises(ValueError, match="positive integer"):
        Experiment(epochs=0)
    with pytest.raises(ValueError, match="boolean"):
        Experiment(fixture="false")
