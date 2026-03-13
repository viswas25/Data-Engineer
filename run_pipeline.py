"""
Pipeline Orchestrator
=====================
End-to-end runner for the Virtual Server Monitoring data pipeline.

Usage:
    python run_pipeline.py [--input <csv_path>] [--output <dir>] [--no-pii-mask] [--no-azure]

Steps:
    1. Ingest     - load CSV, validate schema, quality checks, detect anomalies
    2. Transform  - enrich, compute KPIs, derive alert levels
    3. Load       - push to Azure ADLS + Azure SQL (or local fallback)

Author: Candidate
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("output/pipeline.log", mode="a"),
    ],
)
logger = logging.getLogger("orchestrator")
Path("output").mkdir(exist_ok=True)


def run_pipeline(
    input_file: str = "Sample_Data_Ingestion.csv",
    output_dir: str = "output",
    mask_pii: bool = True,
    skip_azure: bool = False,
):
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("Pipeline START | input=%s | pii_mask=%s", input_file, mask_pii)

    # ── Step 1: Ingest ───────────────────────────────────────────
    logger.info("[STEP 1/3] Ingestion")
    from pipeline.ingestion import ingest_csv
    df_clean, quality_report = ingest_csv(
        filepath=input_file,
        mask_pii_data=mask_pii,
        output_dir=output_dir,
    )

    if not quality_report.is_valid:
        logger.warning("Quality issues found — pipeline continues with best-effort data.")
        logger.warning("Issues: %s", quality_report.issues[:5])

    logger.info("Ingestion complete: %d rows loaded, %d quality issues",
                len(df_clean), len(quality_report.issues))

    # ── Step 2: Transform ────────────────────────────────────────
    logger.info("[STEP 2/3] Transformation")
    from pipeline.transformation import transform
    df_transformed = transform(df_clean, output_dir=output_dir)
    logger.info("Transformation complete: %d rows, %d columns", len(df_transformed), len(df_transformed.columns))

    # ── Step 3: Load ─────────────────────────────────────────────
    if skip_azure:
        logger.info("[STEP 3/3] Load — SKIPPED (--no-azure flag)")
    else:
        logger.info("[STEP 3/3] Load to Azure (with local fallback)")
        from pipeline.azure_loader import load_to_azure
        load_results = load_to_azure(df_transformed, output_dir=output_dir)
        logger.info("Load complete: %s", load_results)

    elapsed = time.time() - t0
    logger.info("Pipeline DONE in %.2fs", elapsed)
    logger.info("=" * 60)

    # Final manifest
    manifest = {
        "input_file": input_file,
        "rows_ingested": len(df_clean),
        "rows_transformed": len(df_transformed),
        "quality_issues": len(quality_report.issues),
        "quality_warnings": len(quality_report.warnings),
        "anomalies_detected": len(quality_report.anomalies),
        "elapsed_seconds": round(elapsed, 2),
        "outputs": {
            "clean_csv": f"{output_dir}/server_logs_clean.csv",
            "transformed_csv": f"{output_dir}/server_logs_transformed.csv",
            "quality_report": f"{output_dir}/quality_report.json",
            "transform_summary": f"{output_dir}/transform_summary.json",
            "pipeline_log": "output/pipeline.log",
        }
    }
    with open(f"{output_dir}/pipeline_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Manifest written to %s/pipeline_manifest.json", output_dir)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Server Monitoring Data Pipeline")
    parser.add_argument("--input", default="Sample_Data_Ingestion.csv", help="Path to input CSV")
    parser.add_argument("--output", default="output", help="Output directory")
    parser.add_argument("--no-pii-mask", action="store_true", help="Skip PII masking")
    parser.add_argument("--no-azure", action="store_true", help="Skip Azure upload (local only)")
    args = parser.parse_args()

    manifest = run_pipeline(
        input_file=args.input,
        output_dir=args.output,
        mask_pii=not args.no_pii_mask,
        skip_azure=args.no_azure,
    )
    print(json.dumps(manifest, indent=2))
