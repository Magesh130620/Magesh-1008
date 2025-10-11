from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from faker import Faker
from pathlib import Path
from tqdm import tqdm

ACTIONS = ["login", "file_read", "file_write", "file_delete", "email_send", "db_query"]
FILE_EXTS = ["zip", "csv", "docx", "pdf", "pptx", "xlsx", None]
DEVICES = ["corp", "personal"]
DEPTS = ["engineering", "sales", "hr", "finance", "it"]


def generate(num_users: int, days: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fake = Faker()
    base_time = datetime.now(timezone.utc) - timedelta(days=days)

    rows = []
    for u in range(num_users):
        user_id = f"user_{u:04d}"
        home_lat, home_lon = fake.latitude(), fake.longitude()
        current_device_pool = {"corp": 1.0, "personal": 0.1}
        for d in range(days):
            day_date = base_time + timedelta(days=d)
            n_events = rng.integers(50, 120)
            for _ in range(n_events):
                t = day_date + timedelta(minutes=int(rng.integers(0, 24*60)))
                action = rng.choice(ACTIONS, p=[0.25, 0.25, 0.2, 0.05, 0.2, 0.05])
                device = rng.choice(DEVICES, p=[current_device_pool["corp"]/(sum(current_device_pool.values())), current_device_pool["personal"]/(sum(current_device_pool.values()))])
                lat_jitter = rng.normal(0, 0.05)
                lon_jitter = rng.normal(0, 0.05)
                file_bytes = int(max(0, rng.normal(2e5, 3e5))) if action.startswith("file_") else 0
                file_ext = rng.choice(FILE_EXTS) if action.startswith("file_") else None
                success = bool(rng.choice([1, 0], p=[0.98, 0.02])) if action == "login" else True
                failed_login_count_1h = 0 if success else int(rng.integers(1, 5))
                session_minutes = float(max(0, rng.normal(30, 20))) if action == "login" else 0.0
                priv_escalation = bool(rng.choice([0, 1], p=[0.995, 0.005]))
                new_device = bool(rng.choice([0, 1], p=[0.98, 0.02]))
                if new_device:
                    current_device_pool["personal"] += 0.05
                after_hours = int(t.hour < 7 or t.hour > 20)
                files_touched_1h = int(max(0, rng.normal(3, 2))) if action.startswith("file_") else 0
                rows.append({
                    "user_id": user_id,
                    "timestamp": t.isoformat(),
                    "action": action,
                    "device_type": device,
                    "geo_lat": float(home_lat) + lat_jitter,
                    "geo_lon": float(home_lon) + lon_jitter,
                    "file_bytes": file_bytes,
                    "file_ext": file_ext,
                    "dept": rng.choice(DEPTS),
                    "success": success,
                    "session_minutes": session_minutes,
                    "priv_escalation": priv_escalation,
                    "new_device": new_device,
                    "after_hours": after_hours,
                    "failed_login_count_1h": failed_login_count_1h,
                    "files_touched_1h": files_touched_1h,
                })
        # Inject rare insider-like spikes
        for _ in range(rng.integers(1, 4)):
            t = base_time + timedelta(days=int(rng.integers(days)))
            for _ in range(rng.integers(20, 60)):
                rows.append({
                    "user_id": user_id,
                    "timestamp": (t + timedelta(minutes=int(rng.integers(0, 60)))).isoformat(),
                    "action": "file_read",
                    "device_type": rng.choice(DEVICES),
                    "geo_lat": float(home_lat) + rng.normal(0.5, 0.1),
                    "geo_lon": float(home_lon) + rng.normal(0.5, 0.1),
                    "file_bytes": int(max(0, rng.normal(5e6, 2e6))),
                    "file_ext": rng.choice(["zip", "csv"]),
                    "dept": rng.choice(DEPTS),
                    "success": True,
                    "session_minutes": 0.0,
                    "priv_escalation": bool(rng.choice([0, 1], p=[0.9, 0.1])),
                    "new_device": bool(rng.choice([0, 1], p=[0.95, 0.05])),
                    "after_hours": 1,
                    "failed_login_count_1h": 0,
                    "files_touched_1h": int(rng.integers(20, 50)),
                })
    df = pd.DataFrame(rows)
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="data/synthetic_events.parquet")
    ap.add_argument("--users", type=int, default=50)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df = generate(args.users, args.days, args.seed)
    df.to_parquet(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
