"""
Data Ingestion Module
=====================
Handles ingestion of server performance CSV data with:
- Schema validation
- Data quality checks
- Anomaly detection
- PII masking (IP addresses, hostnames, admin contact info)

Author: Candidate
Use Case: Virtual Server Monitoring and Performance Optimization
"""

import os
import re
import csv
import uuid
import json
import logging
import hashlib
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Schema definition
# ─────────────────────────────────────────────
EXPECTED_COLUMNS = {
    "Server_ID": str,
    "Hostname": str,
    "IP_Address": str,
    "OS_Type": str,
    "Server_Location": str,
    "CPU_Utilization (%)": float,
    "Memory_Usage (%)": float,
    "Disk_IO (%)": float,
    "Network_Traffic_In (MB/s)": float,
    "Network_Traffic_Out (MB/s)": float,
    "Uptime (Hours)": float,
    "Downtime (Hours)": float,
    "Admin_Name": str,
    "Admin_Email": str,
    "Admin_Phone": str,
    "Log_Timestamp": str,
}

NUMERIC_BOUNDS = {
    "CPU_Utilization (%)": (0, 100),
    "Memory_Usage (%)": (0, 100),
    "Disk_IO (%)": (0, 100),
    "Network_Traffic_In (MB/s)": (0, 10_000),
    "Network_Traffic_Out (MB/s)": (0, 10_000),
    "Uptime (Hours)": (0, 8784),    # max hours in a leap year
    "Downtime (Hours)": (0, 8784),
}

VALID_OS_TYPES = {
    "Windows Server 2022", "Windows Server 2019", "Windows Server 2016",
    "Ubuntu 20.04", "Ubuntu 22.04", "Ubuntu 18.04",
    "Red Hat Enterprise Linux", "CentOS 8", "CentOS 7",
    "Debian 11", "Amazon Linux 2",
}

PII_COLUMNS = ["IP_Address", "Hostname", "Admin_Name", "Admin_Email", "Admin_Phone"]


# ─────────────────────────────────────────────
# PII Handling
# ─────────────────────────────────────────────
def _hash_pii(value: str, salt: str = "neostats_2025") -> str:
    """One-way SHA-256 hash for PII fields. Salt prevents rainbow table attacks."""
    return hashlib.sha256(f"{salt}{value}".encode()).hexdigest()[:16]


def _mask_ip(ip: str) -> str:
    """Mask last two octets of IPv4 address. e.g. 192.168.1.1 -> 192.168.x.x"""
    parts = ip.strip().split(".")
    if len(parts) == 4:
        return f"{parts[0]}.{parts[1]}.x.x"
    return "x.x.x.x"


def mask_pii(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separate PII from the main dataset.
    Returns:
        df_clean   - DataFrame with PII columns replaced by hashed tokens
        df_pii_map - Secure mapping table (store in restricted access storage)
    """
    df = df.copy()
    pii_records = []

    for col in PII_COLUMNS:
        if col not in df.columns:
            continue
        for idx, val in df[col].items():
            token = _hash_pii(str(val))
            pii_records.append({
                "token": token,
                "field": col,
                "original_value": str(val),
                "server_id": df.loc[idx, "Server_ID"],
            })
            if col == "IP_Address":
                df.at[idx, col] = _mask_ip(str(val))
            else:
                df.at[idx, col] = f"MASKED_{token}"

    df_pii_map = pd.DataFrame(pii_records)
    logger.info("PII masking applied to columns: %s", PII_COLUMNS)
    return df, df_pii_map


# ─────────────────────────────────────────────
# Validation & Quality Checks
# ─────────────────────────────────────────────
class DataQualityReport:
    def __init__(self):
        self.issues = []
        self.warnings = []
        self.anomalies = []

    def add_issue(self, row: Optional[int], col: str, message: str):
        self.issues.append({"row": row, "column": col, "message": message})

    def add_warning(self, row: Optional[int], col: str, message: str):
        self.warnings.append({"row": row, "column": col, "message": message})

    def add_anomaly(self, row: Optional[int], col: str, value, message: str):
        self.anomalies.append({"row": row, "column": col, "value": value, "message": message})

    @property
    def is_valid(self) -> bool:
        return len(self.issues) == 0

    def summary(self) -> dict:
        return {
            "valid": self.is_valid,
            "issue_count": len(self.issues),
            "warning_count": len(self.warnings),
            "anomaly_count": len(self.anomalies),
            "issues": self.issues[:20],
            "warnings": self.warnings[:20],
            "anomalies": self.anomalies[:20],
        }


def validate_schema(df: pd.DataFrame, report: DataQualityReport):
    """Check all expected columns are present with correct types."""
    missing = set(EXPECTED_COLUMNS.keys()) - set(df.columns)
    for col in missing:
        report.add_issue(None, col, f"Missing required column: {col}")

    unexpected = set(df.columns) - set(EXPECTED_COLUMNS.keys())
    for col in unexpected:
        report.add_warning(None, col, f"Unexpected column (will be retained): {col}")


def validate_nulls(df: pd.DataFrame, report: DataQualityReport):
    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            continue
        null_rows = df[df[col].isna() | (df[col].astype(str).str.strip() == "")].index.tolist()
        for row in null_rows:
            report.add_issue(int(row), col, f"Null/empty value in required field")


def validate_server_id(df: pd.DataFrame, report: DataQualityReport):
    uuid_pattern = re.compile(
        r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I
    )
    for idx, val in df["Server_ID"].items():
        if not uuid_pattern.match(str(val)):
            report.add_issue(int(idx), "Server_ID", f"Invalid UUID format: {val}")

    dupes = df[df.duplicated(subset=["Server_ID", "Log_Timestamp"], keep=False)]
    if not dupes.empty:
        report.add_warning(None, "Server_ID", f"{len(dupes)} duplicate (Server_ID, Timestamp) pairs found")


def validate_numeric_bounds(df: pd.DataFrame, report: DataQualityReport):
    for col, (lo, hi) in NUMERIC_BOUNDS.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        oob = df[(series < lo) | (series > hi)].index.tolist()
        for row in oob:
            report.add_issue(int(row), col, f"Value {df.loc[row, col]} out of bounds [{lo}, {hi}]")


def validate_uptime_downtime(df: pd.DataFrame, report: DataQualityReport):
    """Uptime + Downtime should equal ~24h per day window (approximate check)."""
    if "Uptime (Hours)" not in df.columns or "Downtime (Hours)" not in df.columns:
        return
    df["_total"] = pd.to_numeric(df["Uptime (Hours)"], errors="coerce") + \
                   pd.to_numeric(df["Downtime (Hours)"], errors="coerce")
    inconsistent = df[abs(df["_total"] - 24) > 0.5].index.tolist()
    for row in inconsistent:
        report.add_warning(int(row), "Uptime/Downtime",
                           f"Uptime+Downtime={df.loc[row,'_total']:.2f}h, expected ~24h")
    df.drop(columns=["_total"], inplace=True)


def validate_timestamp(df: pd.DataFrame, report: DataQualityReport):
    if "Log_Timestamp" not in df.columns:
        return
    for idx, val in df["Log_Timestamp"].items():
        parsed = None
        for fmt in ("%d-%m-%Y %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
            try:
                parsed = datetime.strptime(str(val).strip(), fmt)
                break
            except ValueError:
                continue
        if parsed is None:
            report.add_issue(int(idx), "Log_Timestamp", f"Unparseable timestamp: {val}")


def detect_anomalies(df: pd.DataFrame, report: DataQualityReport):
    """IQR-based statistical anomaly detection for numeric columns."""
    numeric_cols = list(NUMERIC_BOUNDS.keys())
    for col in numeric_cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
        outliers = df[(pd.to_numeric(df[col], errors="coerce") < lo) |
                      (pd.to_numeric(df[col], errors="coerce") > hi)].index.tolist()
        for row in outliers:
            report.add_anomaly(int(row), col, df.loc[row, col],
                               f"Statistical outlier (IQR x3): value={df.loc[row, col]:.2f}, range=[{lo:.2f},{hi:.2f}]")


def validate_email(df: pd.DataFrame, report: DataQualityReport):
    if "Admin_Email" not in df.columns:
        return
    email_pattern = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    for idx, val in df["Admin_Email"].items():
        if not email_pattern.match(str(val)):
            report.add_warning(int(idx), "Admin_Email", f"Potentially invalid email: {val}")


# ─────────────────────────────────────────────
# Type Coercion
# ─────────────────────────────────────────────
def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, dtype in EXPECTED_COLUMNS.items():
        if col not in df.columns:
            continue
        if dtype == float:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        elif dtype == str:
            df[col] = df[col].astype(str).str.strip()
    # Parse timestamp
    if "Log_Timestamp" in df.columns:
        df["Log_Timestamp"] = pd.to_datetime(
            df["Log_Timestamp"], format="%d-%m-%Y %H:%M", errors="coerce"
        )
    return df


# ─────────────────────────────────────────────
# Main ingestion entry point
# ─────────────────────────────────────────────
def ingest_csv(
    filepath: str,
    mask_pii_data: bool = True,
    output_dir: str = "output",
) -> Tuple[pd.DataFrame, DataQualityReport]:
    """
    Full ingestion pipeline for server performance CSV.

    Args:
        filepath:      Path to input CSV file
        mask_pii_data: Whether to apply PII masking (default: True)
        output_dir:    Where to write cleaned + PII mapping files

    Returns:
        (df_clean, quality_report)
    """
    logger.info("Starting ingestion: %s", filepath)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 1. Load
    df = pd.read_csv(filepath)
    logger.info("Loaded %d rows, %d columns", len(df), len(df.columns))

    # 2. Quality checks
    report = DataQualityReport()
    validate_schema(df, report)
    validate_nulls(df, report)
    validate_server_id(df, report)
    validate_numeric_bounds(df, report)
    validate_uptime_downtime(df, report)
    validate_timestamp(df, report)
    validate_email(df, report)
    detect_anomalies(df, report)

    logger.info("Quality report: %d issues, %d warnings, %d anomalies",
                len(report.issues), len(report.warnings), len(report.anomalies))

    # 3. Coerce types
    df = coerce_types(df)

    # 4. PII masking
    if mask_pii_data:
        df, df_pii = mask_pii(df)
        pii_path = os.path.join(output_dir, "pii_mapping.csv")
        df_pii.to_csv(pii_path, index=False)
        logger.info("PII mapping saved to %s (RESTRICTED ACCESS)", pii_path)

    # 5. Save quality report
    report_path = os.path.join(output_dir, "quality_report.json")
    with open(report_path, "w") as f:
        json.dump(report.summary(), f, indent=2)
    logger.info("Quality report saved to %s", report_path)

    # 6. Save cleaned data
    clean_path = os.path.join(output_dir, "server_logs_clean.csv")
    df.to_csv(clean_path, index=False)
    logger.info("Cleaned data saved to %s", clean_path)

    return df, report


if __name__ == "__main__":
    import sys
    filepath = sys.argv[1] if len(sys.argv) > 1 else "Sample_Data_Ingestion.csv"
    df, report = ingest_csv(filepath, output_dir="output")
    print(json.dumps(report.summary(), indent=2))
