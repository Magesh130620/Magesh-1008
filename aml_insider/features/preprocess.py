from __future__ import annotations

from typing import Iterable, List, Tuple
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from pathlib import Path

CATEGORICAL_ACTIONS = [
    "login",
    "file_read",
    "file_write",
    "file_delete",
    "email_send",
    "db_query",
]
CATEGORICAL_FILE_EXT = ["zip", "csv", "docx", "pdf", "pptx", "xlsx"]
CATEGORICAL_DEVICE = ["corp", "personal"]
CATEGORICAL_DEPT = ["engineering"]  # example; extend as needed


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # After hours flag may be provided; ensure numeric
    df["access_after_hours"] = df.get("after_hours", (df["hour"].between(0, 6) | df["hour"].between(20, 23))).astype(int)

    # Geography: simple displacement from previous event per user (km), fallback 0
    df = df.sort_values(["user_id", "timestamp"])  # stable
    prev_lat = df.groupby("user_id")["geo_lat"].shift(1)
    prev_lon = df.groupby("user_id")["geo_lon"].shift(1)
    lat1 = np.radians(prev_lat.fillna(df["geo_lat"]))
    lon1 = np.radians(prev_lon.fillna(df["geo_lon"]))
    lat2 = np.radians(df["geo_lat"]) 
    lon2 = np.radians(df["geo_lon"]) 
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    R = 6371.0
    df["geo_distance_km"] = (R * c).fillna(0.0)

    # Numeric safe fills
    for col in ["file_bytes", "files_touched_1h", "failed_login_count_1h", "session_minutes"]:
        if col not in df:
            df[col] = 0
        df[col] = df[col].fillna(0)

    # Boolean to int
    for col in ["priv_escalation", "new_device", "success"]:
        if col not in df:
            df[col] = False
        df[col] = df[col].fillna(False).astype(int)

    # One-hot encodings
    for action in CATEGORICAL_ACTIONS:
        df[f"action_{action}"] = (df["action"] == action).astype(int)
    for ext in CATEGORICAL_FILE_EXT:
        df[f"file_ext_{ext}"] = (df.get("file_ext", "").fillna("") == ext).astype(int)
    for dev in CATEGORICAL_DEVICE:
        df[f"device_{dev}"] = (df["device_type"] == dev).astype(int)
    for dept in CATEGORICAL_DEPT:
        df[f"dept_{dept}"] = (df.get("dept", "").fillna("") == dept).astype(int)

    # Rolling aggregates examples (per user)
    df["failed_login_1h"] = df.groupby("user_id")["failed_login_count_1h"].transform("sum")
    df["avg_session_minutes"] = (
        df.groupby("user_id")["session_minutes"].transform(lambda s: s.rolling(window=20, min_periods=1).mean())
    )
    df["priv_escalation_1d"] = df.groupby("user_id")["priv_escalation"].transform(lambda s: s.rolling(window=200, min_periods=1).sum())
    df["new_device_7d"] = df.groupby("user_id")["new_device"].transform(lambda s: s.rolling(window=1000, min_periods=1).sum())

    return df


def select_features(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    for feat in features:
        if feat not in df:
            df[feat] = 0
    return df[features]


def fit_scaler(X: pd.DataFrame, scaler_path: str | Path) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X.values)
    Path(scaler_path).parent.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump(scaler, scaler_path)
    return scaler


def load_scaler(scaler_path: str | Path) -> StandardScaler:
    import joblib
    return joblib.load(scaler_path)


def transform_features(X: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(X.values)
