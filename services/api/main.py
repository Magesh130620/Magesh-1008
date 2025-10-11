from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
import torch
from pathlib import Path

from aml_insider.features.preprocess import engineer_features, select_features, load_scaler, transform_features
from aml_insider.models.autoencoder import Autoencoder
from aml_insider.models.online_detector import OnlineAnomalyDetector
from aml_insider.risk.scoring import RiskScorer
from aml_insider.logging_utils import setup_logging, logger
from aml_insider.config import load_yaml
from aml_insider.explain import per_feature_contributions, topk_contributions

app = FastAPI(title="AML Insider Threat Detection API", version="0.1.0")


class EventIn(BaseModel):
    user_id: str
    timestamp: str
    action: str
    device_type: str
    geo_lat: float
    geo_lon: float
    file_bytes: Optional[int] = 0
    file_ext: Optional[str] = None
    dept: Optional[str] = None
    success: Optional[bool] = True
    session_minutes: Optional[float] = 0.0
    priv_escalation: Optional[bool] = False
    new_device: Optional[bool] = False
    after_hours: Optional[bool] = False
    failed_login_count_1h: Optional[int] = 0
    files_touched_1h: Optional[int] = 0


class ScoreOut(BaseModel):
    recon_error: float
    drift: bool
    risk: float


class BatchScoreOut(BaseModel):
    results: List[ScoreOut]


class ExplainOut(BaseModel):
    recon_error: float
    risk: float
    top_contributors: List[Dict[str, float]]


class _ModelState:
    def __init__(self):
        setup_logging()
        cfg = load_yaml("config/online.yaml")["online"]
        self.features = cfg["features"]
        self.scaler = load_scaler(cfg["scaler_path"])
        self.model = Autoencoder(input_dim=len(self.features), hidden_dims=[64, 32], latent_dim=16, dropout=0.1)
        if Path(cfg["model_path"]).exists():
            self.model.load_state_dict(torch.load(cfg["model_path"], map_location="cpu"))
            logger.info("Loaded model weights")
        else:
            logger.warning("Model weights not found; using random init")
        self.detector = OnlineAnomalyDetector(self.model, threshold_sigma=3.0, adwin_delta=cfg.get("adwin_delta", 0.002))
        self.risk = RiskScorer()


STATE = _ModelState()


@app.post("/score", response_model=ScoreOut)
async def score_event(event: EventIn):
    df = pd.DataFrame([event.dict()])
    df_feat = engineer_features(df)
    X = select_features(df_feat, STATE.features)
    Xs = transform_features(X, STATE.scaler)
    err, is_anom, in_drift = STATE.detector.score(Xs[0])
    risk = STATE.risk.score(err, in_drift, context=df_feat.iloc[0].to_dict())
    return ScoreOut(recon_error=err, drift=in_drift, risk=risk)


@app.post("/score_batch", response_model=BatchScoreOut)
async def score_batch(events: List[EventIn]):
    df = pd.DataFrame([e.dict() for e in events])
    df_feat = engineer_features(df)
    X = select_features(df_feat, STATE.features)
    Xs = transform_features(X, STATE.scaler)
    results = []
    for i in range(len(Xs)):
        err, is_anom, in_drift = STATE.detector.score(Xs[i])
        risk = STATE.risk.score(err, in_drift, context=df_feat.iloc[i].to_dict())
        results.append(ScoreOut(recon_error=float(err), drift=bool(in_drift), risk=float(risk)))
    return BatchScoreOut(results=results)


@app.post("/explain", response_model=ExplainOut)
async def explain_event(event: EventIn, top_k: int = 5):
    df = pd.DataFrame([event.dict()])
    df_feat = engineer_features(df)
    X = select_features(df_feat, STATE.features)
    Xs = transform_features(X, STATE.scaler)
    err, is_anom, in_drift = STATE.detector.score(Xs[0])
    risk = STATE.risk.score(err, in_drift, context=df_feat.iloc[0].to_dict())
    contrib = per_feature_contributions(STATE.model, Xs[0])
    top = topk_contributions(contrib, STATE.features, k=top_k)
    top_payload = [{"feature": name, "contribution": float(val)} for name, val in top]
    return ExplainOut(recon_error=float(err), risk=float(risk), top_contributors=top_payload)
