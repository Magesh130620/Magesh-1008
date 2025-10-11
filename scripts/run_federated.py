from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

from aml_insider.config import load_yaml
from aml_insider.features.preprocess import engineer_features, select_features, fit_scaler
from aml_insider.models.autoencoder import Autoencoder
from aml_insider.logging_utils import setup_logging, logger


def local_train(X: np.ndarray, input_dim: int, hidden_dims, latent_dim, dropout, lr, batch_size, epochs) -> Autoencoder:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Autoencoder(input_dim, hidden_dims, latent_dim, dropout).to(device)
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    for _ in range(epochs):
        model.train()
        for (xb,) in dl:
            xb = xb.to(device)
            opt.zero_grad()
            xhat = model(xb)
            loss = loss_fn(xhat, xb)
            loss.backward()
            opt.step()
    return model.cpu()


def average_weights(models: list[Autoencoder]) -> dict:
    # FedAvg parameter averaging
    state_dicts = [m.state_dict() for m in models]
    avg_state = {}
    for k in state_dicts[0].keys():
        avg_state[k] = sum(sd[k] for sd in state_dicts) / len(state_dicts)
    return avg_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config/federated.yaml")
    ap.add_argument("--baseline_cfg", type=str, default="config/baseline.yaml")
    args = ap.parse_args()

    setup_logging()
    fed_cfg = load_yaml(args.config)["federated"]
    base_cfg = load_yaml(args.baseline_cfg)

    df = pd.read_parquet(fed_cfg["dataset_path"])
    df_feat = engineer_features(df)
    features = base_cfg["training"]["features"]
    X = select_features(df_feat, features)
    scaler = fit_scaler(X, base_cfg["training"]["scaler_path"])  # fit global scaler for simplicity
    Xs = scaler.transform(X.values).astype(np.float32)

    num_clients = int(fed_cfg["num_clients"])
    rounds = int(fed_cfg["rounds"])

    input_dim = base_cfg["autoencoder"]["input_dim"]
    hidden_dims = base_cfg["autoencoder"]["hidden_dims"]
    latent_dim = base_cfg["autoencoder"]["latent_dim"]
    dropout = base_cfg["autoencoder"]["dropout"]
    lr = base_cfg["autoencoder"]["lr"]
    batch_size = base_cfg["autoencoder"]["batch_size"]

    Path(fed_cfg["model_out_dir"]).mkdir(parents=True, exist_ok=True)

    # Partition data by user_id to simulate silos
    users = df_feat["user_id"].unique()
    rng = np.random.default_rng(42)
    rng.shuffle(users)
    splits = np.array_split(users, num_clients)
    client_indices = [df_feat.index[df_feat["user_id"].isin(split)].values for split in splits]

    global_state = None
    for r in range(rounds):
        models = []
        logger.info(f"Round {r+1}/{rounds}")
        for ci, idx in enumerate(client_indices):
            Xc = Xs[idx]
            model = local_train(Xc, input_dim, hidden_dims, latent_dim, dropout, lr, batch_size, fed_cfg["local_epochs"])
            if global_state is not None:
                model.load_state_dict(global_state)
            models.append(model)
        global_state = average_weights(models)
        # Save global model
        global_model = Autoencoder(input_dim, hidden_dims, latent_dim, dropout)
        global_model.load_state_dict(global_state)
        out = Path(fed_cfg["model_out_dir"]) / f"round_{r+1}.pt"
        torch.save(global_model.state_dict(), out)
        logger.info(f"Saved global model to {out}")


if __name__ == "__main__":
    main()
