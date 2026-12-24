"""Typed experiment configuration with explicit hardware profiles."""

from dataclasses import dataclass
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class Hardware:
    device: str
    hidden: int
    threads: int
    history: int
    max_snapshot_nodes: int


HARDWARE = {
    "cpu_smoke": Hardware("cpu", 32, 2, 3, 20_000),
    "gpu_6gb": Hardware("cuda", 32, 4, 3, 20_000),
    "gpu_8gb": Hardware("cuda", 64, 4, 3, 30_000),
    "gpu_server": Hardware("cuda", 128, 8, 5, 100_000),
}


@dataclass(frozen=True)
class Experiment:
    raw: str = "datasets/raw/elliptic"
    results: str = "results"
    protocol: str = "prospective"
    model: str = "logistic"
    profile: str = "cpu_smoke"
    seed: int = 17
    epochs: int = 20
    loss: str = "weighted"
    fixture: bool = False
    calibrate: bool = True
    graph_backend: str = "pyg"
    provider_version: str | None = None
    feature_view: str = "default"
    max_incoming_edges: int | None = None
    anomaly_branch: bool = False
    pretrain_epochs: int = 0
    supervised_fraction: float = 1.0
    temporal_interaction: bool = False

    def __post_init__(self) -> None:
        if self.profile not in HARDWARE:
            raise ValueError(f"Unknown profile {self.profile!r}")
        if self.protocol not in {"prospective", "benchmark"}:
            raise ValueError(f"Unknown protocol {self.protocol!r}")
        if self.loss not in {"unweighted", "weighted", "focal"}:
            raise ValueError(f"Unknown loss {self.loss!r}")
        if self.graph_backend not in {"pyg", "native"}:
            raise ValueError(f"Unknown graph backend {self.graph_backend!r}")
        if self.feature_view not in {"default", "snapshot_degree"}:
            raise ValueError(f"Unknown feature view {self.feature_view!r}")
        if self.feature_view != "default" and self.protocol != "prospective":
            raise ValueError("Snapshot degree is a prospective feature view")
        if self.max_incoming_edges is not None and (
            type(self.max_incoming_edges) is not int or self.max_incoming_edges < 1
        ):
            raise ValueError("max_incoming_edges must be a positive integer or null")
        if type(self.anomaly_branch) is not bool or (self.anomaly_branch and self.model != "fusion"):
            raise ValueError("anomaly_branch can only be enabled for fusion")
        if type(self.temporal_interaction) is not bool or (
            self.temporal_interaction and self.model not in {"temporal", "fusion"}
        ):
            raise ValueError("temporal_interaction requires a temporal encoder")
        if type(self.pretrain_epochs) is not int or self.pretrain_epochs < 0:
            raise ValueError("pretrain_epochs must be a nonnegative integer")
        if type(self.supervised_fraction) not in {int, float} or not 0 < self.supervised_fraction <= 1:
            raise ValueError("supervised_fraction must be in (0, 1]")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if type(self.fixture) is not bool or type(self.calibrate) is not bool:
            raise ValueError("fixture and calibrate must be booleans")
        if not all(isinstance(value, str) and value for value in (self.raw, self.results, self.model)):
            raise ValueError("raw, results, and model must be non-empty strings")

    @classmethod
    def read(cls, path: Path) -> "Experiment":
        with path.open("rb") as source:
            values = tomllib.load(source)
        return cls(**values)
