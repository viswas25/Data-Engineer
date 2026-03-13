# Virtual Server Monitoring & Performance Pipeline
**NeoStats Data Engineer Use Case Submission**

---

## Architecture Overview

```
CSV Input
   │
   ▼
┌─────────────────────────────────────────────┐
│  STEP 1 – Ingestion (pipeline/ingestion.py) │
│  • Schema validation                        │
│  • Null / type / bounds checks              │
│  • UUID format & duplicate detection        │
│  • IQR-based anomaly detection              │
│  • PII masking (IP, hostname, admin info)   │
└────────────────┬────────────────────────────┘
                 │  server_logs_clean.csv
                 ▼
┌─────────────────────────────────────────────────┐
│  STEP 2 – Transformation (pipeline/transform)   │
│  • Column name normalisation                    │
│  • Time feature engineering (hour, DOW, week)  │
│  • Server role & OS family enrichment           │
│  • Instance size estimation                     │
│  • KPI derivation:                             │
│      - availability_pct                        │
│      - resource_pressure_score                 │
│      - health_score                            │
│      - alert_level (Critical/Warning/Normal)   │
└────────────────┬────────────────────────────────┘
                 │  server_logs_transformed.csv
                 ▼
┌──────────────────────────────────────────────────┐
│  STEP 3 – Load (pipeline/azure_loader.py)        │
│  • Azure Data Lake Storage Gen2 (Parquet)        │
│    Partition: /year=YYYY/month=MM/day=DD/        │
│  • Azure SQL Database (MERGE upsert)             │
│  • Local file fallback when Azure not configured │
└──────────────────────────────────────────────────┘
                 │
                 ▼
        ┌─────────────────┐
        │  Streamlit      │
        │  Dashboard      │
        │  dashboard/     │
        │  app.py         │
        └─────────────────┘
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python run_pipeline.py --input Sample_Data_Ingestion.csv
```

Output files written to `output/`:
| File | Description |
|------|-------------|
| `server_logs_clean.csv` | PII-masked, type-coerced data |
| `server_logs_transformed.csv` | Enriched dataset with KPIs |
| `pii_mapping.csv` | Secure token ↔ original value map (restricted) |
| `quality_report.json` | Validation issues & anomalies |
| `transform_summary.json` | Pipeline statistics |
| `pipeline_manifest.json` | End-to-end run record |

### 3. Launch the dashboard
```bash
streamlit run dashboard/app.py
```

---

## Azure Configuration

Set these environment variables before running the pipeline in production:

```env
ADLS_ACCOUNT=<your-storage-account>
ADLS_FILESYSTEM=serverperf
ADLS_CONNECTION_STRING=<optional-alternative>

SQL_SERVER=<your-server>.database.windows.net
SQL_DATABASE=ServerMonitoring
SQL_USER=<username>
SQL_PASSWORD=<password>
```

When these are not set, the pipeline writes local Parquet / CSV files as a fallback.

---

## Dataset Schema

| Column | Type | Description |
|--------|------|-------------|
| Server_ID | UUID | Unique server identifier |
| Hostname | string | Server hostname (PII – masked) |
| IP_Address | string | IPv4 address (PII – last 2 octets masked) |
| OS_Type | string | Operating system |
| Server_Location | string | Data centre city/country |
| CPU_Utilization (%) | float | CPU % at log time |
| Memory_Usage (%) | float | RAM usage % |
| Disk_IO (%) | float | Disk I/O utilisation % |
| Network_Traffic_In/Out (MB/s) | float | Network throughput |
| Uptime / Downtime (Hours) | float | Within the ~24h window |
| Admin_* | string | Admin contact info (PII – masked) |
| Log_Timestamp | datetime | When the log was captured |

### Derived Columns (post-transformation)

| Column | Formula |
|--------|---------|
| availability_pct | uptime / (uptime + downtime) × 100 |
| resource_pressure_score | 0.4×CPU + 0.35×Mem + 0.25×Disk |
| health_score | 100 − resource_pressure_score |
| alert_level | Critical (≥90% any metric or avail <90%) / Warning / Normal |

---

## PII Handling

Sensitive fields are handled as follows:

| Field | Treatment |
|-------|-----------|
| IP_Address | Last two octets replaced: 192.168.x.x |
| Hostname | SHA-256 hashed token (MASKED_<hash>) |
| Admin_Name | SHA-256 hashed token |
| Admin_Email | SHA-256 hashed token |
| Admin_Phone | SHA-256 hashed token |

A separate `pii_mapping.csv` preserves the mapping for authorised retrieval.
This file should be stored in a restricted-access container separate from the main data lake path.

---

## Dashboard Features

- **KPI cards** – total servers, avg health score, availability, critical/warning counts  
- **Alert distribution** donut chart  
- **Health score by location** bar chart  
- **OS family distribution**  
- **CPU vs Memory scatter plot** with alert colouring and threshold lines  
- **Resource utilisation time series** (CPU, Memory, Disk I/O)  
- **Network traffic by location** grouped bar  
- **Availability by server role**  
- **CPU heatmap** by hour of day × day of week  
- **Critical servers data table** with alert highlighting  
- **Sidebar filters**: Location / OS Family / Alert Level / Server Role  

---

## Project Structure

```
solution/
├── pipeline/
│   ├── __init__.py
│   ├── ingestion.py        # Step 1: load, validate, PII mask
│   ├── transformation.py   # Step 2: enrich, KPIs, alert levels
│   └── azure_loader.py     # Step 3: ADLS + Azure SQL
├── dashboard/
│   └── app.py              # Streamlit interactive dashboard
├── output/                 # Generated at runtime
├── run_pipeline.py         # CLI orchestrator
├── requirements.txt
└── Sample_Data_Ingestion.csv
```
