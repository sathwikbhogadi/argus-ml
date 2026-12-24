"""Feature reconstruction anomaly baseline, fitted only on training observations."""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from argus.config import HARDWARE, Experiment


@dataclass
class Reconstruction:
    model: nn.Module
    scaler: StandardScaler
    reference: np.ndarray

    @torch.inference_mode()
    def error(self, x: np.ndarray) -> np.ndarray:
        device = next(self.model.parameters()).device
        chunks = []
        for start in range(0, len(x), 2048):
            values = torch.as_tensor(self.scaler.transform(x[start:start + 2048]), device=device)
            chunks.append((self.model(values) - values).square().mean(dim=1).cpu().numpy())
        return np.concatenate(chunks)

    def score(self, x: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.reference, self.error(x), side="right") / len(self.reference)


def fit(config: Experiment, x: np.ndarray, observed_train: np.ndarray) -> tuple[Reconstruction, list]:
    profile = HARDWARE[config.profile]
    if profile.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA profile selected and PyTorch CUDA is unavailable")
    torch.set_num_threads(profile.threads)
    torch.manual_seed(config.seed)
    train = x[observed_train]
    scaler = StandardScaler().fit(train)
    values = torch.as_tensor(scaler.transform(train))
    width = values.shape[1]
    hidden = max(2, min(32, width // 2))
    model = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, width))
    model.to(profile.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = []
    for epoch in range(config.epochs):
        total = 0.0
        for rows in torch.randperm(len(values)).split(1024):
            batch = values[rows].to(profile.device)
            optimizer.zero_grad(set_to_none=True)
            loss = (model(batch) - batch).square().mean()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        history.append({"epoch": epoch + 1, "loss": total / len(values)})
    fitted = Reconstruction(model.eval(), scaler, np.empty(0))
    fitted.reference = np.sort(fitted.error(train))
    return fitted, history
