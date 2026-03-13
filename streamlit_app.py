"""
Virtual Server Monitoring Dashboard
=====================================
Self-contained Streamlit app — no local imports needed.
Deploy directly to Streamlit Community Cloud:
  1. Push this single file + Sample_Data_Ingestion.csv to a public GitHub repo
  2. Go to share.streamlit.io → New app → point to this file

Author: Candidate · NeoStats Data Engineer Selection
"""

import re
import csv
import json
import hashlib
import logging
import io
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from pathlib import Path

logging.basicConfig(level=logging.WARNING)

# ══════════════════════════════════════════════════════════════════════
# ❶  PIPELINE (embedded — no external imports)
# ══════════════════════════════════════════════════════════════════════

NUMERIC_BOUNDS = {
    "CPU_Utilization (%)": (0, 100),
    "Memory_Usage (%)": (0, 100),
    "Disk_IO (%)": (0, 100),
    "Network_Traffic_In (MB/s)": (0, 10_000),
    "Network_Traffic_Out (MB/s)": (0, 10_000),
    "Uptime (Hours)": (0, 8784),
    "Downtime (Hours)": (0, 8784),
}

PII_COLS = ["IP_Address", "Hostname", "Admin_Name", "Admin_Email", "Admin_Phone"]

HOSTNAME_ROLES = {
    "srv-web": "Web Server", "srv-app": "Application Server",
    "srv-db": "Database Server", "srv-api": "API Gateway",
    "srv-backup": "Backup Server", "srv-analytics": "Analytics Server",
    "srv-cache": "Cache Server", "srv-proxy": "Proxy Server",
}

OS_FAMILY = {
    "Windows Server 2022": "Windows", "Windows Server 2019": "Windows",
    "Windows Server 2016": "Windows",
    "Ubuntu 20.04": "Linux", "Ubuntu 22.04": "Linux", "Ubuntu 18.04": "Linux",
    "Red Hat Enterprise Linux": "Linux", "CentOS 8": "Linux", "CentOS 7": "Linux",
    "Debian 11": "Linux", "Amazon Linux 2": "Linux",
}

def _hash(v, salt="neostats_2025"):
    return hashlib.sha256(f"{salt}{v}".encode()).hexdigest()[:16]

def _mask_ip(ip):
    p = str(ip).split(".")
    return f"{p[0]}.{p[1]}.x.x" if len(p) == 4 else "x.x.x.x"

def _instance_size(cpu, mem):
    if cpu < 30 and mem < 50:   return "Small (2 vCPU / 4 GB)"
    if cpu < 60 and mem < 75:   return "Medium (4 vCPU / 16 GB)"
    if cpu < 85:                 return "Large (8 vCPU / 32 GB)"
    return "XLarge (16 vCPU / 64 GB)"

def _server_role(hostname):
    for prefix, role in HOSTNAME_ROLES.items():
        if str(hostname).startswith(prefix):
            return role
    return "Unknown"

def _alert(cpu, mem, disk, avail):
    if cpu >= 90 or mem >= 90 or disk >= 90 or avail < 90:  return "Critical"
    if cpu >= 70 or mem >= 70 or disk >= 70 or avail < 95:  return "Warning"
    return "Normal"

@st.cache_data(show_spinner=False)
def run_pipeline(raw_csv: bytes):
    """Full ingest → transform → return DataFrame + quality dict."""
    df = pd.read_csv(io.BytesIO(raw_csv))
    issues, warnings, anomalies = [], [], []

    # Nulls
    for col in df.columns:
        bad = df[df[col].isna() | (df[col].astype(str).str.strip() == "")].index.tolist()
        for r in bad:
            issues.append(f"Row {r}: null in {col}")

    # Bounds
    for col, (lo, hi) in NUMERIC_BOUNDS.items():
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            for r in df[(s < lo) | (s > hi)].index:
                issues.append(f"Row {r}: {col}={df.loc[r,col]} out of range [{lo},{hi}]")

    # Anomaly (IQR ×3)
    for col in NUMERIC_BOUNDS:
        if col not in df.columns: continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo3, hi3 = q1 - 3*iqr, q3 + 3*iqr
        for r in df[(pd.to_numeric(df[col], errors="coerce") < lo3) |
                    (pd.to_numeric(df[col], errors="coerce") > hi3)].index:
            anomalies.append(f"Row {r}: {col}={df.loc[r,col]:.2f} is statistical outlier")

    # PII mask
    for col in PII_COLS:
        if col not in df.columns: continue
        if col == "IP_Address":
            df[col] = df[col].apply(_mask_ip)
        else:
            df[col] = df[col].apply(lambda v: f"MASKED_{_hash(v)}")

    # Type coerce
    for col in NUMERIC_BOUNDS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "Log_Timestamp" in df.columns:
        df["Log_Timestamp"] = pd.to_datetime(df["Log_Timestamp"], format="%d-%m-%Y %H:%M", errors="coerce")

    # Rename
    rename = {
        "CPU_Utilization (%)": "cpu_pct", "Memory_Usage (%)": "mem_pct",
        "Disk_IO (%)": "disk_pct", "Network_Traffic_In (MB/s)": "net_in",
        "Network_Traffic_Out (MB/s)": "net_out", "Uptime (Hours)": "uptime",
        "Downtime (Hours)": "downtime", "Server_ID": "server_id",
        "Hostname": "hostname", "IP_Address": "ip", "OS_Type": "os_type",
        "Server_Location": "location", "Log_Timestamp": "timestamp",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    # Time features
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["dow"] = ts.dt.day_name()
    df["month"] = ts.dt.month
    df["biz_hours"] = ts.dt.hour.between(8, 18).astype(int)

    # Enrichment
    df["role"] = df["hostname"].apply(_server_role)
    df["os_family"] = df["os_type"].map(OS_FAMILY).fillna("Other")
    df["instance_size"] = df.apply(lambda r: _instance_size(r["cpu_pct"], r["mem_pct"]), axis=1)

    # KPIs
    total = df["uptime"] + df["downtime"]
    df["availability"] = np.where(total > 0, df["uptime"] / total * 100, 100.0).round(2)
    df["net_total"] = (df["net_in"] + df["net_out"]).round(2)
    df["pressure"] = (0.4*df["cpu_pct"] + 0.35*df["mem_pct"] + 0.25*df["disk_pct"]).round(2)
    df["health"] = (100 - df["pressure"]).clip(0, 100).round(2)
    df["alert"] = df.apply(lambda r: _alert(r["cpu_pct"], r["mem_pct"], r["disk_pct"], r["availability"]), axis=1)

    quality = {
        "rows": len(df), "issues": len(issues), "warnings": len(warnings),
        "anomalies": len(anomalies),
        "issue_list": issues[:10], "anomaly_list": anomalies[:10],
    }
    return df, quality


# ══════════════════════════════════════════════════════════════════════
# ❷  APP LAYOUT
# ══════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Server Performance Monitor | NeoStats",
    page_icon="🖥️", layout="wide",
    initial_sidebar_state="expanded",
)

ALERT_COL = {"Critical": "#e74c3c", "Warning": "#f39c12", "Normal": "#2ecc71"}

# ── Header ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: white; border-radius: 8px; padding: 16px 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08); text-align: center;
    }
    .metric-val { font-size: 2rem; font-weight: 700; margin: 0; }
    .metric-lbl { font-size: 0.8rem; color: #64748b; margin: 0; }
    .stApp > header { background: transparent; }
    h1 { color: #065A82; }
</style>
""", unsafe_allow_html=True)

st.title("🖥️ Virtual Server Monitoring Dashboard")
st.caption("NeoStats Data Engineering Pipeline · Ingestion → Transformation → Insights")

# ── Data loading ──────────────────────────────────────────────────────
DATA_PATHS = [
    Path(__file__).parent / "Sample_Data_Ingestion.csv",
    Path("Sample_Data_Ingestion.csv"),
    Path(__file__).parent.parent / "Sample_Data_Ingestion.csv",
]

raw_bytes = None
for p in DATA_PATHS:
    if p.exists():
        raw_bytes = p.read_bytes()
        break

if raw_bytes is None:
    st.info("📂 No data file found at default path. Upload your CSV below.")
    uploaded = st.file_uploader("Upload Sample_Data_Ingestion.csv", type="csv")
    if uploaded:
        raw_bytes = uploaded.read()
    else:
        st.stop()

with st.spinner("Running pipeline…"):
    df_all, quality = run_pipeline(raw_bytes)

# ── Sidebar filters ───────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/server.png", width=60)
    st.title("Filters")
    st.markdown("---")

    locs = ["All"] + sorted(df_all["location"].dropna().unique().tolist())
    sel_loc = st.selectbox("📍 Location", locs)

    os_opts = ["All"] + sorted(df_all["os_family"].dropna().unique().tolist())
    sel_os = st.selectbox("💿 OS Family", os_opts)

    alert_opts = ["All", "Critical", "Warning", "Normal"]
    sel_alert = st.selectbox("🚨 Alert Level", alert_opts)

    role_opts = ["All"] + sorted(df_all["role"].dropna().unique().tolist())
    sel_role = st.selectbox("🗂️ Server Role", role_opts)

    st.markdown("---")
    st.markdown("**Pipeline Quality**")
    c1, c2 = st.columns(2)
    c1.metric("Issues", quality["issues"], delta=None)
    c2.metric("Anomalies", quality["anomalies"], delta=None)
    st.caption(f"{quality['rows']} records processed")

# ── Apply filters ─────────────────────────────────────────────────────
df = df_all.copy()
if sel_loc != "All":   df = df[df["location"] == sel_loc]
if sel_os != "All":    df = df[df["os_family"] == sel_os]
if sel_alert != "All": df = df[df["alert"] == sel_alert]
if sel_role != "All":  df = df[df["role"] == sel_role]

st.markdown(f"**{len(df)}** records shown (of {len(df_all)} total)")
st.markdown("---")

# ── KPI row ───────────────────────────────────────────────────────────
k = st.columns(5)
k[0].metric("🖥️ Servers",        df["server_id"].nunique())
k[1].metric("💚 Avg Health",     f"{df['health'].mean():.1f}%")
k[2].metric("⏱️ Avg Availability", f"{df['availability'].mean():.1f}%")
k[3].metric("🔴 Critical",       int((df["alert"] == "Critical").sum()))
k[4].metric("🟡 Warning",        int((df["alert"] == "Warning").sum()))

st.markdown("---")

# ── Row 1: Alert donut | Health by location | OS family ───────────────
c1, c2, c3 = st.columns(3)

with c1:
    st.subheader("Alert Distribution")
    ac = df["alert"].value_counts().reset_index()
    ac.columns = ["Alert", "Count"]
    fig = px.pie(ac, names="Alert", values="Count",
                 color="Alert", color_discrete_map=ALERT_COL, hole=0.45)
    fig.update_traces(textinfo="percent+label")
    fig.update_layout(height=300, showlegend=False, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.subheader("Health Score by Location")
    lh = df.groupby("location")["health"].mean().reset_index()
    lh.columns = ["Location", "Health"]
    fig = px.bar(lh.sort_values("Health"), x="Health", y="Location",
                 orientation="h", color="Health",
                 color_continuous_scale="RdYlGn", range_color=[0, 100])
    fig.update_layout(height=300, margin=dict(t=10, b=10), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

with c3:
    st.subheader("OS Family Distribution")
    of = df["os_family"].value_counts().reset_index()
    of.columns = ["OS Family", "Count"]
    fig = px.bar(of, x="OS Family", y="Count",
                 color="OS Family", color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(height=300, margin=dict(t=10, b=10), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ── Row 2: CPU vs Memory scatter | Resource time series ───────────────
c4, c5 = st.columns(2)

with c4:
    st.subheader("CPU vs Memory Utilisation")
    fig = px.scatter(df, x="cpu_pct", y="mem_pct", color="alert",
                     color_discrete_map=ALERT_COL,
                     hover_data=["server_id", "location", "os_type", "health"],
                     labels={"cpu_pct": "CPU (%)", "mem_pct": "Memory (%)"},
                     opacity=0.7)
    fig.add_hline(y=85, line_dash="dash", line_color="orange",
                  annotation_text="Mem 85%", annotation_position="right")
    fig.add_vline(x=85, line_dash="dash", line_color="orange",
                  annotation_text="CPU 85%")
    fig.update_layout(height=370, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

with c5:
    st.subheader("Resource Utilisation Over Time")
    ts_df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    ts_agg = ts_df.groupby("timestamp").agg(
        cpu=("cpu_pct","mean"), mem=("mem_pct","mean"), disk=("disk_pct","mean")
    ).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts_agg["timestamp"], y=ts_agg["cpu"],
                             name="CPU %", line=dict(color="#e74c3c")))
    fig.add_trace(go.Scatter(x=ts_agg["timestamp"], y=ts_agg["mem"],
                             name="Memory %", line=dict(color="#3498db")))
    fig.add_trace(go.Scatter(x=ts_agg["timestamp"], y=ts_agg["disk"],
                             name="Disk I/O %", line=dict(color="#2ecc71")))
    fig.update_layout(height=370, margin=dict(t=10, b=10),
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ── Row 3: Network traffic | Availability by role ─────────────────────
c6, c7 = st.columns(2)

with c6:
    st.subheader("Network Traffic by Location")
    net = df.groupby("location").agg(
        net_in=("net_in","mean"), net_out=("net_out","mean")
    ).reset_index()
    fig = go.Figure([
        go.Bar(name="Avg In (MB/s)",  x=net["location"], y=net["net_in"],
               marker_color="#3498db"),
        go.Bar(name="Avg Out (MB/s)", x=net["location"], y=net["net_out"],
               marker_color="#e67e22"),
    ])
    fig.update_layout(barmode="group", height=320, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

with c7:
    st.subheader("Availability % by Server Role")
    av = df.groupby("role")["availability"].mean().reset_index()
    av.columns = ["Role", "Availability"]
    fig = px.bar(av.sort_values("Availability"),
                 x="Availability", y="Role", orientation="h",
                 color="Availability", color_continuous_scale="RdYlGn",
                 range_color=[70, 100])
    fig.update_layout(height=320, margin=dict(t=10, b=10), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ── Row 4: Heatmap | Instance size ────────────────────────────────────
c8, c9 = st.columns([1.3, 0.7])

with c8:
    st.subheader("CPU Heatmap — Hour × Day of Week")
    day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    h_df = df.groupby(["dow","hour"])["cpu_pct"].mean().reset_index()
    h_piv = h_df.pivot(index="dow", columns="hour", values="cpu_pct")
    h_piv = h_piv.reindex([d for d in day_order if d in h_piv.index])
    fig = px.imshow(h_piv, color_continuous_scale="RdYlGn_r",
                    labels=dict(x="Hour", y="Day", color="CPU %"), aspect="auto")
    fig.update_layout(height=300, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

with c9:
    st.subheader("Instance Size Mix")
    ins = df["instance_size"].value_counts().reset_index()
    ins.columns = ["Size", "Count"]
    fig = px.pie(ins, names="Size", values="Count", hole=0.35)
    fig.update_layout(height=300, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ── Row 5: Health score distribution ─────────────────────────────────
st.subheader("Health Score Distribution by Alert Level")
fig = px.histogram(df, x="health", color="alert", nbins=30,
                   color_discrete_map=ALERT_COL, barmode="overlay",
                   labels={"health": "Health Score", "alert": "Alert Level"},
                   opacity=0.75)
fig.add_vline(x=df["health"].mean(), line_dash="dash", line_color="#065A82",
              annotation_text=f"Mean: {df['health'].mean():.1f}", annotation_position="top right")
fig.update_layout(height=280, margin=dict(t=10, b=10))
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ── Row 6: Critical servers table ─────────────────────────────────────
st.subheader("🔴 Critical & Warning Servers")
crit = df[df["alert"].isin(["Critical","Warning"])][
    ["server_id","hostname","location","role","os_type",
     "cpu_pct","mem_pct","disk_pct","availability","health","alert"]
].sort_values("health").head(50).reset_index(drop=True)

crit.columns = ["Server ID","Hostname","Location","Role","OS",
                "CPU %","Mem %","Disk %","Avail %","Health","Alert"]

def style_alert(val):
    color = {"Critical":"#e74c3c","Warning":"#f39c12","Normal":"#2ecc71"}.get(val,"")
    return f"background-color:{color};color:white;font-weight:bold" if color else ""

if not crit.empty:
    styled = (crit.style
              .applymap(style_alert, subset=["Alert"])
              .format({"CPU %":"{:.1f}","Mem %":"{:.1f}","Disk %":"{:.1f}",
                       "Avail %":"{:.1f}","Health":"{:.1f}"}))
    st.dataframe(styled, use_container_width=True, height=400)
else:
    st.success("✅ No critical or warning servers match the current filters.")

# ── Row 7: Dataset preview & quality report ───────────────────────────
with st.expander("📋 Data Quality Report"):
    qa1, qa2, qa3 = st.columns(3)
    qa1.metric("Validation Issues", quality["issues"])
    qa2.metric("Warnings", quality["warnings"])
    qa3.metric("Anomalies Detected", quality["anomalies"])
    if quality["issue_list"]:
        st.markdown("**Top Issues:**")
        for i in quality["issue_list"]:
            st.markdown(f"- {i}")
    if quality["anomaly_list"]:
        st.markdown("**Statistical Anomalies (IQR ×3):**")
        for a in quality["anomaly_list"]:
            st.markdown(f"- {a}")

with st.expander("🔍 Transformed Dataset Preview"):
    st.dataframe(df.head(20), use_container_width=True)
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    st.download_button("⬇️ Download Transformed CSV",
                       data=buf.getvalue(),
                       file_name="server_logs_transformed.csv",
                       mime="text/csv")

st.markdown("---")
st.caption("Built for NeoStats Data Engineer selection · Pipeline: Pandas · Dashboard: Streamlit + Plotly · Azure ADLS Gen2 + SQL ready")
