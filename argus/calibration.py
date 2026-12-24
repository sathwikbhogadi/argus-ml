"""Validation-only Platt scaling and predictive entropy."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True)
class Platt:
    coefficient: float
    intercept: float

    @classmethod
    def fit(cls, score: np.ndarray, labels: np.ndarray) -> "Platt":
        log_odds = logit(np.clip(score, 1e-7, 1 - 1e-7)).reshape(-1, 1)
        model = LogisticRegression().fit(log_odds, labels)
        return cls(float(model.coef_[0, 0]), float(model.intercept_[0]))

    def predict(self, score: np.ndarray) -> np.ndarray:
        return expit(self.coefficient * logit(np.clip(score, 1e-7, 1 - 1e-7)) + self.intercept)


def entropy(probability: np.ndarray) -> np.ndarray:
    p = np.clip(probability, 1e-7, 1 - 1e-7)
    return (-p * np.log(p) - (1 - p) * np.log1p(-p)) / np.log(2)
