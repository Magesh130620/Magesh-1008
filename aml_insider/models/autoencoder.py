from __future__ import annotations

from typing import Sequence
import torch
from torch import nn


class MLPEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Sequence[int], latent_dim: int, dropout: float = 0.0):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, latent_dim), nn.ReLU()]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPDecoder(nn.Module):
    def __init__(self, latent_dim: int, hidden_dims: Sequence[int], output_dim: int, dropout: float = 0.0):
        super().__init__()
        layers = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, output_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Sequence[int], latent_dim: int, dropout: float = 0.0):
        super().__init__()
        self.encoder = MLPEncoder(input_dim, hidden_dims, latent_dim, dropout)
        self.decoder = MLPDecoder(latent_dim, hidden_dims, input_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat

    def reconstruct_error(self, x: torch.Tensor) -> torch.Tensor:
        x_hat = self.forward(x)
        return torch.mean((x - x_hat) ** 2, dim=1)
