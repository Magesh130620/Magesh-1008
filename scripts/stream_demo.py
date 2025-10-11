from __future__ import annotations

import argparse
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from aml_insider.features.preprocess import engineer_features, select_features, load_scaler, transform_features
from aml_insider.config import load_yaml
from aml_insider.models.autoencoder import Autoencoder
from aml_insider.models.online_detector import OnlineAnomalyDetector
from aml_insider.logging_utils import setup_logging, logger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config/online.yaml")
    ap.add_argument("--data", type=str, default="data/synthetic_events.parquet")
    args = ap.parse_args()

    setup_logging()
    yml = load_yaml(args.config)["online"]
    features = yml["features"]
    scaler = load_scaler(yml["scaler_path"])

    input_dim = len(features)
    model = Autoencoder(input_dim=input_dim, hidden_dims=[64, 32], latent_dim=16, dropout=0.1)
    if Path(yml["model_path"]).exists():
        model.load_state_dict(torch.load(yml["model_path"], map_location="cpu"))
        logger.info(f"Loaded model from {yml['model_path']}")
    else:
        logger.warning("Model not found; using randomly initialized weights")

    det = OnlineAnomalyDetector(model, threshold_sigma=3.0, adwin_delta=yml.get("adwin_delta", 0.002))

    df = pd.read_parquet(args.data)
    df_feat = engineer_features(df)

    X = select_features(df_feat, features)
    Xs = transform_features(X, scaler)

    anom_count = 0
    for i in range(len(Xs)):
        err, is_anom, in_drift = det.score(Xs[i])
        if is_anom:
            anom_count += 1
        if i % 5000 == 0 and i > 0:
            logger.info(f"i={i} err={err:.5f} anom={is_anom} drift={in_drift} anom_count={anom_count}")

    logger.info(f"Finished stream. total={len(Xs)} anomalies={anom_count}")


if __name__ == "__main__":
    main()
