"""
Data Transformation Module
===========================
Transforms raw ingested server logs into enriched, analytics-ready datasets.

Steps:
  1. Standardise column names
  2. Parse & engineer time features
  3. Compute derived KPIs (health score, alert level, availability %)
  4. Enrich with instance-size metadata based on hostname convention
  5. Categorise OS families
  6. Rolling / lag features for trend analysis

Author: Candidate
Use Case: Virtual Server Monitoring and Performance Optimization
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Static metadata mappings
# ─────────────────────────────────────────────
HOSTNAME_TO_ROLE = {
    "srv-web": "Web Server",
    "srv-app": "Application Server",
    "srv-db": "Database Server",
    "srv-api": "API Gateway",
    "srv-backup": "Backup Server",
    "srv-analytics": "Analytics Server",
    "srv-cache": "Cache Server",
    "srv-proxy": "Proxy Server",
}

OS_FAMILY_MAP = {
    "Windows Server 2022": "Windows",
    "Windows Server 2019": "Windows",
    "Windows Server 2016": "Windows",
    "Ubuntu 20.04": "Linux",
    "Ubuntu 22.04": "Linux",
    "Ubuntu 18.04": "Linux",
    "Red Hat Enterprise Linux": "Linux",
    "CentOS 8": "Linux",
    "CentOS 7": "Linux",
    "Debian 11": "Linux",
    "Amazon Linux 2": "Linux",
}

# Simulate instance sizes based on reported CPU+Memory profile
# In production this would come from the cloud provider's metadata API
def _estimate_instance_size(cpu: float, mem: float) -> str:
    if cpu < 30 and mem < 50:
        return "Small (2 vCPU / 4 GB)"
    elif cpu < 60 and mem < 75:
        return "Medium (4 vCPU / 16 GB)"
    elif cpu < 85:
        return "Large (8 vCPU / 32 GB)"
    else:
        return "XLarge (16 vCPU / 64 GB)"


# ─────────────────────────────────────────────
# Transformation steps
# ─────────────────────────────────────────────
def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names to snake_case for SQL/warehouse compatibility."""
    rename_map = {
        "CPU_Utilization (%)": "cpu_utilization_pct",
        "Memory_Usage (%)": "memory_usage_pct",
        "Disk_IO (%)": "disk_io_pct",
        "Network_Traffic_In (MB/s)": "network_in_mbps",
        "Network_Traffic_Out (MB/s)": "network_out_mbps",
        "Uptime (Hours)": "uptime_hours",
        "Downtime (Hours)": "downtime_hours",
        "Server_ID": "server_id",
        "Hostname": "hostname",
        "IP_Address": "ip_address",
        "OS_Type": "os_type",
        "Server_Location": "server_location",
        "Admin_Name": "admin_name",
        "Admin_Email": "admin_email",
        "Admin_Phone": "admin_phone",
        "Log_Timestamp": "log_timestamp",
    }
    return df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})


def parse_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract temporal features useful for trend detection."""
    df = df.copy()
    ts = pd.to_datetime(df["log_timestamp"], errors="coerce")
    df["log_timestamp"] = ts
    df["log_date"] = ts.dt.date
    df["log_hour"] = ts.dt.hour
    df["log_day_of_week"] = ts.dt.day_name()
    df["log_week"] = ts.dt.isocalendar().week.astype(int)
    df["log_month"] = ts.dt.month
    df["is_business_hours"] = ts.dt.hour.between(8, 18).astype(int)
    return df


def enrich_server_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Add server role, OS family, and estimated instance size."""
    df = df.copy()

    # Server role from hostname prefix
    def get_role(hostname: str) -> str:
        for prefix, role in HOSTNAME_TO_ROLE.items():
            if str(hostname).startswith(prefix):
                return role
        return "Unknown"

    df["server_role"] = df["hostname"].apply(get_role)
    df["os_family"] = df["os_type"].map(OS_FAMILY_MAP).fillna("Other")
    df["instance_size"] = df.apply(
        lambda r: _estimate_instance_size(r["cpu_utilization_pct"], r["memory_usage_pct"]),
        axis=1
    )
    return df


def compute_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive key performance indicators:
    - availability_pct: time the server was up
    - total_network_mbps: combined in+out traffic
    - resource_pressure_score: weighted composite of CPU, Memory, Disk I/O
    - health_score: 100 - resource_pressure (higher = healthier)
    - alert_level: Critical / Warning / Normal based on thresholds
    """
    df = df.copy()

    # Availability
    total = df["uptime_hours"] + df["downtime_hours"]
    df["availability_pct"] = np.where(
        total > 0, (df["uptime_hours"] / total) * 100, 100.0
    ).round(2)

    # Network
    df["total_network_mbps"] = (df["network_in_mbps"] + df["network_out_mbps"]).round(2)

    # Resource pressure (weighted composite)
    df["resource_pressure_score"] = (
        0.4 * df["cpu_utilization_pct"] +
        0.35 * df["memory_usage_pct"] +
        0.25 * df["disk_io_pct"]
    ).round(2)

    # Health score (inverse)
    df["health_score"] = (100 - df["resource_pressure_score"]).clip(0, 100).round(2)

    # Alert level
    def alert_level(row):
        if row["cpu_utilization_pct"] >= 90 or row["memory_usage_pct"] >= 90 or \
           row["disk_io_pct"] >= 90 or row["availability_pct"] < 90:
            return "Critical"
        elif row["cpu_utilization_pct"] >= 70 or row["memory_usage_pct"] >= 70 or \
             row["disk_io_pct"] >= 70 or row["availability_pct"] < 95:
            return "Warning"
        return "Normal"

    df["alert_level"] = df.apply(alert_level, axis=1)

    # CPU + Memory stress flag
    df["high_cpu_flag"] = (df["cpu_utilization_pct"] >= 85).astype(int)
    df["high_memory_flag"] = (df["memory_usage_pct"] >= 85).astype(int)
    df["high_disk_flag"] = (df["disk_io_pct"] >= 85).astype(int)

    return df


def sort_and_deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by server + timestamp; drop exact duplicate rows."""
    df = df.drop_duplicates()
    if "log_timestamp" in df.columns:
        df = df.sort_values(["server_id", "log_timestamp"]).reset_index(drop=True)
    return df


def add_row_id(df: pd.DataFrame) -> pd.DataFrame:
    """Add a surrogate row key for warehouse upserts."""
    df = df.copy()
    df.insert(0, "row_id", range(1, len(df) + 1))
    return df


# ─────────────────────────────────────────────
# Main transformation entry point
# ─────────────────────────────────────────────
def transform(
    df: pd.DataFrame,
    output_dir: str = "output",
) -> pd.DataFrame:
    """
    Full transformation pipeline.

    Args:
        df:         Cleaned DataFrame from the ingestion step
        output_dir: Where to write the transformed dataset

    Returns:
        df_transformed
    """
    logger.info("Starting transformation: %d rows", len(df))

    df = rename_columns(df)
    df = parse_time_features(df)
    df = enrich_server_metadata(df)
    df = compute_kpis(df)
    df = sort_and_deduplicate(df)
    df = add_row_id(df)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = f"{output_dir}/server_logs_transformed.csv"
    df.to_csv(out_path, index=False)
    logger.info("Transformed dataset saved to %s (%d rows, %d cols)", out_path, len(df), len(df.columns))

    # Summary stats
    stats = {
        "total_records": len(df),
        "servers": df["server_id"].nunique(),
        "date_range": [str(df["log_timestamp"].min()), str(df["log_timestamp"].max())],
        "alert_distribution": df["alert_level"].value_counts().to_dict(),
        "avg_health_score": round(df["health_score"].mean(), 2),
        "avg_availability_pct": round(df["availability_pct"].mean(), 2),
        "critical_servers": df[df["alert_level"] == "Critical"]["server_id"].nunique(),
    }
    import json
    with open(f"{output_dir}/transform_summary.json", "w") as f:
        json.dump(stats, f, indent=2)
    logger.info("Transform summary: %s", stats)

    return df


if __name__ == "__main__":
    import sys
    from ingestion import ingest_csv
    filepath = sys.argv[1] if len(sys.argv) > 1 else "Sample_Data_Ingestion.csv"
    df_clean, _ = ingest_csv(filepath, output_dir="output")
    df_transformed = transform(df_clean, output_dir="output")
    print(df_transformed[["server_id", "alert_level", "health_score", "availability_pct"]].head(10).to_string())
