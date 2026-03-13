"""
Azure Storage Loader
====================
Loads the transformed dataset into:
  - Azure Data Lake Storage Gen2 (primary cold/warm storage)
  - Azure SQL Database (hot path for dashboard queries)

In the absence of live Azure credentials, this module:
  - Provides the complete implementation ready to plug in credentials
  - Falls back to local file output for local/demo execution
  - Logs every step with clear markers of what would happen in production

Dependencies (install once):
    pip install azure-storage-file-datalake azure-identity pyodbc sqlalchemy

Author: Candidate
Use Case: Virtual Server Monitoring and Performance Optimization
"""

import os
import logging
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Azure Data Lake Storage Gen2
# ─────────────────────────────────────────────
class ADLSLoader:
    """
    Uploads DataFrames as Parquet files to Azure Data Lake Storage Gen2.

    Partition scheme: /server_logs/year=YYYY/month=MM/day=DD/<file>.parquet
    This enables efficient Hive-compatible partition pruning in Synapse Analytics.
    """

    def __init__(
        self,
        account_name: str,
        filesystem_name: str,
        credential=None,
        connection_string: Optional[str] = None,
    ):
        """
        Args:
            account_name:       ADLS storage account name
            filesystem_name:    Container / filesystem name
            credential:         azure.identity credential (DefaultAzureCredential recommended)
            connection_string:  Alternative: full connection string (for dev/test)
        """
        self.account_name = account_name
        self.filesystem_name = filesystem_name
        self._client = None

        try:
            from azure.storage.filedatalake import DataLakeServiceClient
            if connection_string:
                self._client = DataLakeServiceClient.from_connection_string(connection_string)
            elif credential:
                url = f"https://{account_name}.dfs.core.windows.net"
                self._client = DataLakeServiceClient(account_url=url, credential=credential)
            logger.info("ADLS client initialised for account: %s", account_name)
        except ImportError:
            logger.warning("azure-storage-file-datalake not installed. Running in LOCAL mode.")
        except Exception as e:
            logger.warning("ADLS init failed (%s). Running in LOCAL mode.", e)

    def upload_dataframe(
        self,
        df: pd.DataFrame,
        base_path: str = "server_logs",
        partition_col: str = "log_timestamp",
        local_fallback_dir: Optional[str] = "output/adls_local",
    ) -> str:
        """
        Upload DataFrame partitioned by date.
        Returns the remote (or local fallback) path.
        """
        now = df[partition_col].max() if partition_col in df.columns else datetime.utcnow()
        if hasattr(now, "year"):
            partition = f"{base_path}/year={now.year}/month={now.month:02d}/day={now.day:02d}"
        else:
            partition = base_path

        filename = f"server_perf_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.parquet"
        remote_path = f"{partition}/{filename}"

        if self._client is None:
            # Local fallback
            local_dir = Path(local_fallback_dir) / partition
            local_dir.mkdir(parents=True, exist_ok=True)
            local_path = local_dir / filename
            df.to_parquet(local_path, index=False, engine="pyarrow")
            logger.info("[LOCAL] Parquet written to: %s", local_path)
            return str(local_path)

        # Production ADLS upload
        import io
        buffer = io.BytesIO()
        df.to_parquet(buffer, index=False, engine="pyarrow")
        buffer.seek(0)

        fs_client = self._client.get_file_system_client(self.filesystem_name)
        file_client = fs_client.get_file_client(remote_path)
        file_client.upload_data(buffer.read(), overwrite=True)
        logger.info("[ADLS] Uploaded %d rows to: %s/%s", len(df), self.filesystem_name, remote_path)
        return remote_path


# ─────────────────────────────────────────────
# Azure SQL Database
# ─────────────────────────────────────────────
DDL_SERVER_LOGS = """
IF NOT EXISTS (
    SELECT * FROM sys.tables WHERE name = 'server_performance_logs'
)
BEGIN
    CREATE TABLE dbo.server_performance_logs (
        row_id                  INT PRIMARY KEY,
        server_id               NVARCHAR(36) NOT NULL,
        hostname                NVARCHAR(100),
        ip_address              NVARCHAR(20),
        os_type                 NVARCHAR(100),
        os_family               NVARCHAR(50),
        server_location         NVARCHAR(100),
        server_role             NVARCHAR(100),
        instance_size           NVARCHAR(100),
        cpu_utilization_pct     FLOAT,
        memory_usage_pct        FLOAT,
        disk_io_pct             FLOAT,
        network_in_mbps         FLOAT,
        network_out_mbps        FLOAT,
        total_network_mbps      FLOAT,
        uptime_hours            FLOAT,
        downtime_hours          FLOAT,
        availability_pct        FLOAT,
        resource_pressure_score FLOAT,
        health_score            FLOAT,
        alert_level             NVARCHAR(20),
        high_cpu_flag           INT,
        high_memory_flag        INT,
        high_disk_flag          INT,
        log_timestamp           DATETIME2,
        log_date                DATE,
        log_hour                INT,
        log_day_of_week         NVARCHAR(20),
        log_week                INT,
        log_month               INT,
        is_business_hours       INT,
        admin_name              NVARCHAR(200),
        admin_email             NVARCHAR(200),
        admin_phone             NVARCHAR(50)
    );
END
"""

UPSERT_SQL = """
MERGE dbo.server_performance_logs AS target
USING (SELECT * FROM #staging) AS source
ON target.row_id = source.row_id
WHEN MATCHED THEN UPDATE SET
    cpu_utilization_pct = source.cpu_utilization_pct,
    memory_usage_pct    = source.memory_usage_pct,
    alert_level         = source.alert_level,
    health_score        = source.health_score
WHEN NOT MATCHED BY TARGET THEN INSERT VALUES (
    source.row_id, source.server_id, source.hostname, source.ip_address,
    source.os_type, source.os_family, source.server_location, source.server_role,
    source.instance_size, source.cpu_utilization_pct, source.memory_usage_pct,
    source.disk_io_pct, source.network_in_mbps, source.network_out_mbps,
    source.total_network_mbps, source.uptime_hours, source.downtime_hours,
    source.availability_pct, source.resource_pressure_score, source.health_score,
    source.alert_level, source.high_cpu_flag, source.high_memory_flag, source.high_disk_flag,
    source.log_timestamp, source.log_date, source.log_hour, source.log_day_of_week,
    source.log_week, source.log_month, source.is_business_hours,
    source.admin_name, source.admin_email, source.admin_phone
);
"""


class AzureSQLLoader:
    """
    Bulk-loads the transformed DataFrame into Azure SQL Database using SQLAlchemy.
    """

    def __init__(
        self,
        server: str,
        database: str,
        username: str,
        password: str,
        driver: str = "ODBC Driver 17 for SQL Server",
    ):
        self._engine = None
        conn_str = (
            f"mssql+pyodbc://{username}:{password}@{server}/{database}"
            f"?driver={driver.replace(' ', '+')}"
        )
        try:
            from sqlalchemy import create_engine
            self._engine = create_engine(conn_str, fast_executemany=True)
            logger.info("SQL engine ready: %s / %s", server, database)
        except Exception as e:
            logger.warning("SQL engine init failed (%s). Using local CSV fallback.", e)

    def create_table_if_not_exists(self):
        if self._engine is None:
            return
        with self._engine.begin() as conn:
            conn.execute(DDL_SERVER_LOGS)

    def load(
        self,
        df: pd.DataFrame,
        table_name: str = "server_performance_logs",
        if_exists: str = "append",   # "replace" to truncate & reload
        local_fallback_dir: Optional[str] = "output/sql_local",
    ) -> int:
        """
        Load DataFrame to Azure SQL. Returns rows written.
        Falls back to CSV if no SQL connection available.
        """
        if self._engine is None:
            Path(local_fallback_dir).mkdir(parents=True, exist_ok=True)
            fallback = f"{local_fallback_dir}/{table_name}.csv"
            df.to_csv(fallback, index=False)
            logger.info("[LOCAL SQL FALLBACK] Written %d rows to %s", len(df), fallback)
            return len(df)

        self.create_table_if_not_exists()
        df.to_sql(table_name, self._engine, if_exists=if_exists, index=False, chunksize=500)
        logger.info("[SQL] Loaded %d rows into %s", len(df), table_name)
        return len(df)


# ─────────────────────────────────────────────
# Helper: run with local fallback (demo mode)
# ─────────────────────────────────────────────
def load_to_azure(
    df: pd.DataFrame,
    adls_account: str = os.getenv("ADLS_ACCOUNT", ""),
    adls_filesystem: str = os.getenv("ADLS_FILESYSTEM", "serverperf"),
    sql_server: str = os.getenv("SQL_SERVER", ""),
    sql_db: str = os.getenv("SQL_DATABASE", "ServerMonitoring"),
    sql_user: str = os.getenv("SQL_USER", ""),
    sql_password: str = os.getenv("SQL_PASSWORD", ""),
    output_dir: str = "output",
) -> dict:
    """
    Top-level loader called by the pipeline orchestrator.
    Gracefully falls back to local file writes when Azure is not configured.
    """
    results = {}

    # ADLS
    adls = ADLSLoader(
        account_name=adls_account,
        filesystem_name=adls_filesystem,
        connection_string=os.getenv("ADLS_CONNECTION_STRING"),
    )
    results["adls_path"] = adls.upload_dataframe(
        df, local_fallback_dir=f"{output_dir}/adls_local"
    )

    # SQL
    sql = AzureSQLLoader(
        server=sql_server,
        database=sql_db,
        username=sql_user,
        password=sql_password,
    )
    results["sql_rows_loaded"] = sql.load(
        df, local_fallback_dir=f"{output_dir}/sql_local"
    )

    return results


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from ingestion import ingest_csv
    from transformation import transform

    filepath = sys.argv[1] if len(sys.argv) > 1 else "Sample_Data_Ingestion.csv"
    df_clean, _ = ingest_csv(filepath, output_dir="output")
    df_transformed = transform(df_clean, output_dir="output")
    result = load_to_azure(df_transformed, output_dir="output")
    print("Load results:", result)
