from __future__ import annotations

import streamlit as st
import pandas as pd
import requests
from pathlib import Path

st.set_page_config(page_title="Insider Threat Dashboard", layout="wide")

st.title("Insider Threat Monitoring")

col1, col2 = st.columns([2, 1])

with col2:
    st.subheader("Live Scoring")
    with st.form("score_form"):
        user_id = st.text_input("User ID", "user_0001")
        timestamp = st.text_input("Timestamp (ISO)")
        action = st.selectbox("Action", ["login", "file_read", "file_write", "file_delete", "email_send", "db_query"])
        device_type = st.selectbox("Device", ["corp", "personal"]) 
        geo_lat = st.number_input("Latitude", value=37.7749)
        geo_lon = st.number_input("Longitude", value=-122.4194)
        file_bytes = st.number_input("File bytes", value=0)
        file_ext = st.selectbox("File ext", ["", "zip", "csv", "docx", "pdf", "pptx", "xlsx"]) or None
        dept = st.selectbox("Dept", ["", "engineering", "sales", "hr", "finance", "it"]) or None
        success = st.checkbox("Success", value=True)
        session_minutes = st.number_input("Session minutes", value=0.0)
        priv_escalation = st.checkbox("Priv escalation", value=False)
        new_device = st.checkbox("New device", value=False)
        after_hours = st.checkbox("After hours", value=False)
        failed_login_count_1h = st.number_input("Failed login 1h", value=0)
        files_touched_1h = st.number_input("Files touched 1h", value=0)
        submitted = st.form_submit_button("Score")

    if submitted:
        payload = {
            "user_id": user_id,
            "timestamp": timestamp or pd.Timestamp.utcnow().isoformat(),
            "action": action,
            "device_type": device_type,
            "geo_lat": geo_lat,
            "geo_lon": geo_lon,
            "file_bytes": file_bytes,
            "file_ext": file_ext,
            "dept": dept,
            "success": success,
            "session_minutes": session_minutes,
            "priv_escalation": priv_escalation,
            "new_device": new_device,
            "after_hours": after_hours,
            "failed_login_count_1h": failed_login_count_1h,
            "files_touched_1h": files_touched_1h,
        }
        try:
            resp = requests.post("http://localhost:8000/score", json=payload, timeout=10)
            if resp.ok:
                data = resp.json()
                st.success(f"Risk={data['risk']:.3f} | ReconErr={data['recon_error']:.4f} | Drift={data['drift']}")
            else:
                st.error(f"API error: {resp.status_code} {resp.text}")
        except Exception as e:
            st.error(str(e))

with col1:
    st.subheader("Model Artifacts")
    art_dir = Path("artifacts")
    models = sorted(art_dir.glob("*.pt")) if art_dir.exists() else []
    if not models:
        st.info("No model artifacts found. Use the training script to create one.")
    else:
        st.write({m.name: m.stat().st_size for m in models})

    st.subheader("Dataset Preview")
    data_path = Path("data/synthetic_events.parquet")
    if data_path.exists():
        import pandas as pd
        df = pd.read_parquet(data_path)
        st.dataframe(df.head(50))
    else:
        st.info("No dataset found. Generate synthetic data via: python scripts/generate_synthetic.py")
