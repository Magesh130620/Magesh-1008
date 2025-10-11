from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from datetime import datetime


@dataclass
class Event:
    user_id: str
    timestamp: datetime
    action: str  # e.g., login, file_read, file_write, email_send, db_query
    device_type: str  # corp, personal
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
