"""
Virtual Server Monitoring Dashboard
=====================================
Streamlit-based interactive dashboard for server performance data.
Runs locally and can be deployed to Streamlit Cloud / Azure App Service.

Run:
    streamlit run dashboard/app.py

Author: Candidate
"""

import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Server Performance Monitor",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ALERT_COLORS = {"Critical": "#e74c3c", "Warning": "#f39c12", "Normal": "#2ecc71"}

# ─────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_data() -> pd.DataFrame:
    """Load transformed data, running pipeline if output doesn't exist."""
    out_path = Path(__file__).parent.parent / "output" / "server_logs_transformed.csv"
    if not out_path.exists():
        from pipeline.ingestion import ingest_csv
        from pipeline.transformation import transform
        csv_path = Path(__file__).parent.parent / "Sample_Data_Ingestion.csv"
        df_clean, _ = ingest_csv(str(csv_path), output_dir="output")
        return transform(df_clean, output_dir="output")
    df = pd.read_csv(out_path)
    df["log_timestamp"] = pd.to_datetime(df["log_timestamp"], errors="coerce")
    return df


df_all = load_data()

# ─────────────────────────────────────────────
# Sidebar – Filters
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("🖥️ Server Monitor")
    st.markdown("---")

    locations = ["All"] + sorted(df_all["server_location"].dropna().unique().tolist())
    sel_location = st.selectbox("📍 Location", locations)

    os_families = ["All"] + sorted(df_all["os_family"].dropna().unique().tolist())
    sel_os = st.selectbox("💿 OS Family", os_families)

    alert_options = ["All"] + sorted(df_all["alert_level"].dropna().unique().tolist())
    sel_alert = st.selectbox("🚨 Alert Level", alert_options)

    server_roles = ["All"] + sorted(df_all["server_role"].dropna().unique().tolist())
    sel_role = st.selectbox("🗂️ Server Role", server_roles)

    st.markdown("---")
    st.caption("NeoStats — Server Performance Pipeline")

# Apply filters
df = df_all.copy()
if sel_location != "All":
    df = df[df["server_location"] == sel_location]
if sel_os != "All":
    df = df[df["os_family"] == sel_os]
if sel_alert != "All":
    df = df[df["alert_level"] == sel_alert]
if sel_role != "All":
    df = df[df["server_role"] == sel_role]

# ─────────────────────────────────────────────
# Page: Overview
# ─────────────────────────────────────────────
st.title("🖥️ Virtual Server Monitoring Dashboard")
st.markdown(f"Showing **{len(df)}** of {len(df_all)} server log records")

# KPI Row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Servers", df["server_id"].nunique())
k2.metric("Avg Health Score", f"{df['health_score'].mean():.1f}%")
k3.metric("Avg Availability", f"{df['availability_pct'].mean():.1f}%")
k4.metric("🔴 Critical", int((df["alert_level"] == "Critical").sum()))
k5.metric("🟡 Warning", int((df["alert_level"] == "Warning").sum()))

st.markdown("---")

# ─────────────────────────────────────────────
# Row 1: Alert distribution + Health gauge
# ─────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    st.subheader("Alert Level Distribution")
    alert_counts = df["alert_level"].value_counts().reset_index()
    alert_counts.columns = ["Alert Level", "Count"]
    fig = px.pie(
        alert_counts, names="Alert Level", values="Count",
        color="Alert Level",
        color_discrete_map=ALERT_COLORS,
        hole=0.45,
    )
    fig.update_traces(textinfo="percent+label")
    fig.update_layout(height=300, showlegend=False, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Health Score by Location")
    loc_health = df.groupby("server_location")["health_score"].mean().reset_index()
    loc_health.columns = ["Location", "Avg Health Score"]
    fig = px.bar(
        loc_health.sort_values("Avg Health Score"),
        x="Avg Health Score", y="Location", orientation="h",
        color="Avg Health Score",
        color_continuous_scale="RdYlGn",
        range_color=[0, 100],
    )
    fig.update_layout(height=300, margin=dict(t=10, b=10), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

with col3:
    st.subheader("OS Family Distribution")
    os_counts = df["os_family"].value_counts().reset_index()
    os_counts.columns = ["OS Family", "Count"]
    fig = px.bar(
        os_counts, x="OS Family", y="Count",
        color="OS Family",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(height=300, margin=dict(t=10, b=10), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
# Row 2: CPU / Memory / Disk scatter + time series
# ─────────────────────────────────────────────
st.markdown("---")
col4, col5 = st.columns([1, 1])

with col4:
    st.subheader("CPU vs Memory Utilization")
    fig = px.scatter(
        df,
        x="cpu_utilization_pct",
        y="memory_usage_pct",
        color="alert_level",
        color_discrete_map=ALERT_COLORS,
        hover_data=["server_id", "server_location", "os_type", "health_score"],
        labels={"cpu_utilization_pct": "CPU (%)", "memory_usage_pct": "Memory (%)"},
        opacity=0.7,
    )
    fig.add_hline(y=85, line_dash="dash", line_color="orange", annotation_text="Mem 85% threshold")
    fig.add_vline(x=85, line_dash="dash", line_color="orange", annotation_text="CPU 85%")
    fig.update_layout(height=370, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col5:
    st.subheader("Resource Utilization Over Time")
    ts_df = df.dropna(subset=["log_timestamp"]).sort_values("log_timestamp")
    ts_agg = ts_df.groupby("log_timestamp").agg(
        cpu=("cpu_utilization_pct", "mean"),
        mem=("memory_usage_pct", "mean"),
        disk=("disk_io_pct", "mean"),
    ).reset_index()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts_agg["log_timestamp"], y=ts_agg["cpu"], name="CPU %", line=dict(color="#e74c3c")))
    fig.add_trace(go.Scatter(x=ts_agg["log_timestamp"], y=ts_agg["mem"], name="Memory %", line=dict(color="#3498db")))
    fig.add_trace(go.Scatter(x=ts_agg["log_timestamp"], y=ts_agg["disk"], name="Disk I/O %", line=dict(color="#2ecc71")))
    fig.update_layout(height=370, margin=dict(t=10, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
# Row 3: Network + Availability
# ─────────────────────────────────────────────
st.markdown("---")
col6, col7 = st.columns([1, 1])

with col6:
    st.subheader("Network Traffic by Location")
    net_df = df.groupby("server_location").agg(
        net_in=("network_in_mbps", "mean"),
        net_out=("network_out_mbps", "mean"),
    ).reset_index()
    fig = go.Figure(data=[
        go.Bar(name="Avg In (MB/s)", x=net_df["server_location"], y=net_df["net_in"], marker_color="#3498db"),
        go.Bar(name="Avg Out (MB/s)", x=net_df["server_location"], y=net_df["net_out"], marker_color="#e67e22"),
    ])
    fig.update_layout(barmode="group", height=320, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col7:
    st.subheader("Availability % by Server Role")
    avail_df = df.groupby("server_role")["availability_pct"].mean().reset_index()
    avail_df.columns = ["Server Role", "Avg Availability (%)"]
    fig = px.bar(
        avail_df.sort_values("Avg Availability (%)"),
        x="Avg Availability (%)", y="Server Role", orientation="h",
        color="Avg Availability (%)",
        color_continuous_scale="RdYlGn",
        range_color=[70, 100],
    )
    fig.update_layout(height=320, margin=dict(t=10, b=10), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
# Row 4: Heatmap + Instance size
# ─────────────────────────────────────────────
st.markdown("---")
col8, col9 = st.columns([1.2, 0.8])

with col8:
    st.subheader("CPU Utilization Heatmap (Hour × Day)")
    if "log_hour" in df.columns and "log_day_of_week" in df.columns:
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        heat_df = df.groupby(["log_day_of_week", "log_hour"])["cpu_utilization_pct"].mean().reset_index()
        heat_pivot = heat_df.pivot(index="log_day_of_week", columns="log_hour", values="cpu_utilization_pct")
        heat_pivot = heat_pivot.reindex([d for d in day_order if d in heat_pivot.index])
        fig = px.imshow(
            heat_pivot,
            color_continuous_scale="RdYlGn_r",
            labels=dict(x="Hour of Day", y="Day", color="CPU %"),
            aspect="auto",
        )
        fig.update_layout(height=300, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

with col9:
    st.subheader("Instance Size Distribution")
    inst_df = df["instance_size"].value_counts().reset_index()
    inst_df.columns = ["Instance Size", "Count"]
    fig = px.pie(inst_df, names="Instance Size", values="Count", hole=0.3)
    fig.update_layout(height=300, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
# Row 5: Critical servers table
# ─────────────────────────────────────────────
st.markdown("---")
st.subheader("🔴 Critical & Warning Servers")
critical_df = df[df["alert_level"].isin(["Critical", "Warning"])][
    ["server_id", "hostname", "server_location", "server_role", "os_type",
     "cpu_utilization_pct", "memory_usage_pct", "disk_io_pct",
     "availability_pct", "health_score", "alert_level"]
].sort_values("health_score").head(50)

def color_alert(val):
    color = ALERT_COLORS.get(val, "white")
    return f"background-color: {color}; color: white; font-weight: bold"

if not critical_df.empty:
    styled = critical_df.style.applymap(color_alert, subset=["alert_level"]) \
        .format({
            "cpu_utilization_pct": "{:.1f}%",
            "memory_usage_pct": "{:.1f}%",
            "disk_io_pct": "{:.1f}%",
            "availability_pct": "{:.1f}%",
            "health_score": "{:.1f}",
        })
    st.dataframe(styled, use_container_width=True, height=400)
else:
    st.info("No critical or warning servers match the current filters.")

# ─────────────────────────────────────────────
# Row 6: Data Quality Summary
# ─────────────────────────────────────────────
with st.expander("📋 Data Quality Report"):
    report_path = Path(__file__).parent.parent / "output" / "quality_report.json"
    if report_path.exists():
        with open(report_path) as f:
            report = json.load(f)
        c1, c2, c3 = st.columns(3)
        c1.metric("Issues", report.get("issue_count", 0))
        c2.metric("Warnings", report.get("warning_count", 0))
        c3.metric("Anomalies", report.get("anomaly_count", 0))
        if report.get("anomalies"):
            st.json(report["anomalies"][:10])
    else:
        st.info("Run the pipeline first to generate quality report.")

st.markdown("---")
st.caption("Built for NeoStats Data Engineer selection process · Pipeline: Pandas + Azure ADLS/SQL · Dashboard: Streamlit + Plotly")
