"""Model registry used by experiment configuration and reporting."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    family: str
    score: str


MODELS = {
    "logistic": ModelSpec("classical", "classifier"),
    "random_forest": ModelSpec("classical", "classifier"),
    "xgboost": ModelSpec("classical", "classifier"),
    "isolation_forest": ModelSpec("anomaly", "anomaly"),
    "mlp": ModelSpec("classical", "classifier"),
    "autoencoder": ModelSpec("neural", "anomaly"),
    "gcn": ModelSpec("graph", "classifier"),
    "sage": ModelSpec("graph", "classifier"),
    "gat": ModelSpec("graph", "classifier"),
    "temporal": ModelSpec("graph", "classifier"),
    "fusion": ModelSpec("graph", "classifier"),
}
