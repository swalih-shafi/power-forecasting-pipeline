"""
Data processing: join raw CSVs and derive features.

Takes validated raw CSVs and produces:
- Combined dataset with all variables aligned on timestamp_utc
- Derived columns: total_wind_mw, residual_load_mw

Output: data/processed/combined.parquet
"""
import logging
from pathlib import Path

import pandas as pd

from src.config import (
    RAW_FILES,
    PROCESSED_DIR,
    PROCESSED_FILES,
    LOGS_DIR,
)

LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "processing.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def load_raw_csv(filepath: Path, value_col: str) -> pd.DataFrame:
    """
    Load raw CSV and extract only timestamp_utc and value column.
    
    Args:
        filepath: Path to raw CSV
        value_col: Name of the value column to extract
        
    Returns:
        DataFrame with timestamp_utc (as index) and value column
    """
    logger.info(f"Loading {filepath}")
    df = pd.read_csv(filepath)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    
    df = df[["timestamp_utc", value_col]].copy()
    df = df.set_index("timestamp_utc")
    
    logger.info(f"  Loaded {len(df)} rows, column: {value_col}")
    return df


def join_datasets() -> pd.DataFrame:
    """
    Join all raw datasets on timestamp_utc.
    
    Uses outer join to preserve all timestamps, then reports alignment.
    
    Returns:
        Combined DataFrame indexed by timestamp_utc
    """
    logger.info("=" * 60)
    logger.info("Joining datasets")
    logger.info("=" * 60)
    
    prices = load_raw_csv(RAW_FILES["day_ahead_prices"], "price_eur_mwh")
    load = load_raw_csv(RAW_FILES["load"], "load_mw")
    wind_onshore = load_raw_csv(RAW_FILES["wind_onshore"], "wind_onshore_mw")
    wind_offshore = load_raw_csv(RAW_FILES["wind_offshore"], "wind_offshore_mw")
    
    combined = prices.join(load, how="outer")
    combined = combined.join(wind_onshore, how="outer")
    combined = combined.join(wind_offshore, how="outer")
    
    combined = combined.sort_index()
    
    logger.info(f"Combined dataset: {len(combined)} rows")
    
    for col in combined.columns:
        nulls = combined[col].isna().sum()
        if nulls > 0:
            logger.warning(f"  {col}: {nulls} missing values")
    
    return combined


def interpolate_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill small gaps (nulls) in the data using strictly causal methods.
    
    IMPORTANT (leakage): we avoid linear interpolation because it uses future
    values to fill missing timestamps (feature leakage in time series settings).
    Instead we forward-fill small gaps (past -> present) for fundamentals only.

    Notes:
    - We do NOT fill the target (`price_eur_mwh`) here. If price is missing, it
      will remain NaN and be dropped downstream during modeling.
    - Forward-fill is limited to short gaps (<= 3 consecutive hours) to avoid
      smearing stale values across long outages.
    """
    df = df.copy()

    causal_fill_cols = [
        "load_mw",
        "wind_onshore_mw",
        "wind_offshore_mw",
    ]

    for col in causal_fill_cols:
        if col not in df.columns:
            continue

        null_count = df[col].isna().sum()
        if null_count > 0:
            logger.info(f"  Forward-filling {null_count} nulls in {col} (limit=3, causal)")
            df[col] = df[col].ffill(limit=3)

            remaining = df[col].isna().sum()
            if remaining > 0:
                logger.warning(f"  {remaining} nulls remain in {col} after forward-fill (gaps > 3h or leading nulls)")

    return df


def derive_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived columns.
    
    - total_wind_mw = wind_onshore_mw + wind_offshore_mw
    - residual_load_mw = load_mw - total_wind_mw
    """
    logger.info("Deriving columns")
    
    df = df.copy()
    
    df["total_wind_mw"] = df["wind_onshore_mw"] + df["wind_offshore_mw"]
    
    df["residual_load_mw"] = df["load_mw"] - df["total_wind_mw"]
    
    logger.info("  Added: total_wind_mw, residual_load_mw")
    
    return df


def report_alignment(df: pd.DataFrame) -> dict:
    """
    Generate alignment report showing data completeness.
    
    Returns:
        Dict with alignment statistics
    """
    total_rows = len(df)
    
    stats = {
        "total_rows": total_rows,
        "complete_rows": df.dropna().shape[0],
        "columns": {},
    }
    
    for col in df.columns:
        non_null = df[col].notna().sum()
        stats["columns"][col] = {
            "non_null": non_null,
            "null": total_rows - non_null,
            "coverage_pct": round(100 * non_null / total_rows, 2),
        }
    
    return stats


def save_processed(df: pd.DataFrame) -> Path:
    """
    Save processed DataFrame to parquet.
    
    Returns:
        Path to saved file
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    output_path = PROCESSED_FILES["combined"]
    df.to_parquet(output_path)
    
    logger.info(f"Saved processed data to {output_path}")
    return output_path


def print_processing_summary(df: pd.DataFrame, stats: dict) -> None:
    """Print human-readable processing summary."""
    print("\n" + "=" * 70)
    print("PROCESSING SUMMARY")
    print("=" * 70)
    
    print(f"\nTotal rows: {stats['total_rows']:,}")
    print(f"Complete rows (no nulls): {stats['complete_rows']:,}")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    
    print("\nColumn coverage:")
    for col, col_stats in stats["columns"].items():
        print(f"  {col}: {col_stats['coverage_pct']}% ({col_stats['null']} nulls)")
    
    print("\nSample data (first 3 rows):")
    print(df.head(3).to_string())
    
    print("\nSample data (last 3 rows):")
    print(df.tail(3).to_string())
    
    print("\n" + "=" * 70 + "\n")


def run_processing() -> pd.DataFrame:
    """
    Main entry point: join datasets, derive columns, save output.
    
    Returns:
        Processed DataFrame
    """
    combined = join_datasets()
    
    combined = interpolate_gaps(combined)
    
    combined = derive_columns(combined)
    
    stats = report_alignment(combined)
    
    save_processed(combined)
    
    print_processing_summary(combined, stats)
    
    return combined


if __name__ == "__main__":
    run_processing()

