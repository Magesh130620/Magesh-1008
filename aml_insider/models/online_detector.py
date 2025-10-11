from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
from river.drift import ADWIN


@dataclass
class OnlineState:
    mean: float = 0.0
    var: float = 1.0
    count: int = 0


class OnlineAnomalyDetector:
    def __init__(self, model: torch.nn.Module, threshold_sigma: float = 3.0, adwin_delta: float = 0.002):
        self.model = model.eval()
        self.threshold_sigma = threshold_sigma
        self.state = OnlineState()
        self.adwin = ADWIN(delta=adwin_delta)

    def update_stats(self, err: float) -> None:
        # Welford's algorithm
        self.state.count += 1
        if self.state.count == 1:
            self.state.mean = err
            self.state.var = 0.0
            return
        delta = err - self.state.mean
        self.state.mean += delta / self.state.count
        delta2 = err - self.state.mean
        self.state.var += delta * delta2

    def get_threshold(self) -> float:
        if self.state.count < 2:
            return float('inf')
        std = np.sqrt(self.state.var / (self.state.count - 1))
        return self.state.mean + self.threshold_sigma * std

    def score(self, x: np.ndarray) -> tuple[float, bool, bool]:
        with torch.no_grad():
            xt = torch.tensor(x, dtype=torch.float32)
            if xt.ndim == 1:
                xt = xt.unsqueeze(0)
            err = self.model.reconstruct_error(xt).cpu().numpy()[0]
        # Update drift detector
        in_drift = self.adwin.update(err)
        # Update running stats
        self.update_stats(float(err))
        threshold = self.get_threshold()
        is_anom = err > threshold
        return float(err), bool(is_anom), bool(in_drift)
