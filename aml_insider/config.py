from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class AutoencoderConfig:
    input_dim: int
    hidden_dims: list[int]
    latent_dim: int
    dropout: float = 0.0
    lr: float = 1e-3
    batch_size: int = 256
    epochs: int = 20


@dataclass
class TrainingConfig:
    dataset_path: str
    features: list[str]
    scaler_path: str
    model_path: str
    seed: int = 42
    validation_split: float = 0.1


@dataclass
class OnlineConfig:
    features: list[str]
    model_path: str
    scaler_path: str
    adwin_delta: float = 0.002


@dataclass
class FederatedConfig:
    dataset_path: str
    num_clients: int
    local_epochs: int
    rounds: int
    model_out_dir: str


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
