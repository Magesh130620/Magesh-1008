from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

from aml_insider.config import load_yaml, AutoencoderConfig, TrainingConfig
from aml_insider.features.preprocess import engineer_features, select_features, fit_scaler
from aml_insider.models.autoencoder import Autoencoder
from aml_insider.logging_utils import setup_logging, logger


def train(cfg_model: AutoencoderConfig, cfg_train: TrainingConfig) -> None:
    df = pd.read_parquet(cfg_train.dataset_path)
    df_feat = engineer_features(df)
    X = select_features(df_feat, cfg_train.features)

    scaler = fit_scaler(X, cfg_train.scaler_path)
    Xs = scaler.transform(X.values).astype(np.float32)

    X_train, X_val = train_test_split(Xs, test_size=cfg_train.validation_split, random_state=cfg_train.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Autoencoder(
        input_dim=cfg_model.input_dim,
        hidden_dims=cfg_model.hidden_dims,
        latent_dim=cfg_model.latent_dim,
        dropout=cfg_model.dropout,
    ).to(device)

    ds_train = TensorDataset(torch.tensor(X_train))
    ds_val = TensorDataset(torch.tensor(X_val))
    dl_train = DataLoader(ds_train, batch_size=cfg_model.batch_size, shuffle=True)
    dl_val = DataLoader(ds_val, batch_size=cfg_model.batch_size)

    criterion = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=cfg_model.lr)

    best_val = float("inf")
    for epoch in range(cfg_model.epochs):
        model.train()
        total = 0.0
        for (xb,) in dl_train:
            xb = xb.to(device)
            opt.zero_grad()
            xhat = model(xb)
            loss = criterion(xhat, xb)
            loss.backward()
            opt.step()
            total += loss.item() * xb.size(0)
        train_loss = total / len(ds_train)

        model.eval()
        with torch.no_grad():
            total = 0.0
            for (xb,) in dl_val:
                xb = xb.to(device)
                xhat = model(xb)
                loss = criterion(xhat, xb)
                total += loss.item() * xb.size(0)
            val_loss = total / len(ds_val)

        logger.info(f"epoch={epoch+1} train_loss={train_loss:.5f} val_loss={val_loss:.5f}")
        if val_loss < best_val:
            best_val = val_loss
            Path(cfg_train.model_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), cfg_train.model_path)
            logger.info(f"Saved best model to {cfg_train.model_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config/baseline.yaml")
    args = ap.parse_args()
    setup_logging()

    yml = load_yaml(args.config)
    ae_cfg = AutoencoderConfig(**yml["autoencoder"]) 
    tr_cfg = TrainingConfig(**yml["training"]) 
    if ae_cfg.input_dim != len(tr_cfg.features):
        raise ValueError(f"input_dim {ae_cfg.input_dim} != num features {len(tr_cfg.features)}")
    train(ae_cfg, tr_cfg)


if __name__ == "__main__":
    main()
