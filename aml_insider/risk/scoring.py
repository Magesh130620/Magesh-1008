from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any
import numpy as np


@dataclass
class RiskWeights:
    recon_error_w: float = 0.6
    drift_w: float = 0.1
    context_w: float = 0.3


class RiskScorer:
    def __init__(self, weights: RiskWeights | None = None):
        self.weights = weights or RiskWeights()

    def score(self, recon_error: float, in_drift: bool, context: Dict[str, Any] | None = None) -> float:
        context = context or {}
        drift_score = 1.0 if in_drift else 0.0

        # Example contextual boosts
        after_hours = float(context.get("after_hours", 0))
        priv_escalation = float(context.get("priv_escalation", 0))
        new_device = float(context.get("new_device", 0))
        failed_logins = float(context.get("failed_login_1h", 0))
        files_touched = float(context.get("files_touched_1h", 0))

        # Normalize contextual inputs (simple min-max caps)
        failed_logins_norm = min(failed_logins / 5.0, 1.0)
        files_touched_norm = min(files_touched / 50.0, 1.0)

        context_raw = (
            0.25 * after_hours
            + 0.25 * priv_escalation
            + 0.2 * new_device
            + 0.15 * failed_logins_norm
            + 0.15 * files_touched_norm
        )

        # Combine
        w = self.weights
        risk = w.recon_error_w * np.tanh(recon_error) + w.drift_w * drift_score + w.context_w * context_raw
        # Bound to [0,1]
        risk = float(max(0.0, min(1.0, risk)))
        return risk
