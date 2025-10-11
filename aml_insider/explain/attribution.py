from __future__ import annotations

from typing import List, Tuple
import numpy as np
import torch


def per_feature_contributions(model: torch.nn.Module, x: np.ndarray) -> np.ndarray:
    """Return squared reconstruction error per feature for a single example."""
    with torch.no_grad():
        xt = torch.tensor(x, dtype=torch.float32)
        if xt.ndim == 1:
            xt = xt.unsqueeze(0)
        xhat = model(xt).cpu().numpy()[0]
    contrib = (x - xhat) ** 2
    return contrib


def topk_contributions(contrib: np.ndarray, feature_names: List[str], k: int = 5) -> List[Tuple[str, float]]:
    pairs = list(zip(feature_names, contrib.tolist()))
    pairs.sort(key=lambda t: t[1], reverse=True)
    return pairs[:k]
