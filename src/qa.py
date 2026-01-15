"""
Data Quality (QA) checks for raw CSV files.

Checks performed per dataset:
- Duplicate timestamps
- Missing hours (gaps in UTC sequence)
- Null values
- Value range sanity
- Coverage (date range)

Outputs:
- QA report CSV
- Console summary
"""
import logging
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import (
    RAW_FILES,
    OUTPUTS_DIR,
    LOGS_DIR,
)

LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "qa.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


# QA Configuration
VALUE_BOUNDS = {
    "price_eur_mwh": (-500, 3000),      # Negative prices possible, extreme spikes happen
    "load_mw": (0, 100_000),             # Load must be positive
    "wind_onshore_mw": (0, 60_000),      # Wind must be positive
    "wind_offshore_mw": (0, 20_000),     # Offshore capacity smaller
}


@dataclass
class QAResult:
    """Result of QA checks for a single dataset."""
    dataset: str
    filepath: str
    total_rows: int
    duplicates: int
    gaps: int
    missing_hours: list
    nulls: int
    min_value: float
    max_value: float
    out_of_range: int
    start_date: str
    end_date: str
    status: str  # PASS, WARN, FAIL
    
    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "filepath": self.filepath,
            "total_rows": self.total_rows,
            "duplicates": self.duplicates,
            "gaps": self.gaps,
            "missing_hours_count": len(self.missing_hours),
            "nulls": self.nulls,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "out_of_range": self.out_of_range,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "status": self.status,
        }


def load_raw_csv(filepath: Path) -> pd.DataFrame:
    """Load raw CSV and parse timestamp_utc as datetime."""
    df = pd.read_csv(filepath)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df


def get_value_column(df: pd.DataFrame) -> str:
    """Identify the value column (the one that's not metadata)."""
    metadata_cols = {
        "timestamp_local", "timezone", "timestamp_utc",
        "bidding_zone", "unit", "dataset", "source"
    }
    value_cols = [c for c in df.columns if c not in metadata_cols]
    if len(value_cols) != 1:
        raise ValueError(f"Expected 1 value column, found: {value_cols}")
    return value_cols[0]


def check_duplicates(df: pd.DataFrame) -> int:
    """Count duplicate UTC timestamps."""
    return df["timestamp_utc"].duplicated().sum()


def check_gaps(df: pd.DataFrame) -> tuple[int, list]:
    """
    Check for missing hours in UTC sequence.
    
    Returns:
        Tuple of (gap_count, list_of_missing_timestamps)
    """
    df_sorted = df.sort_values("timestamp_utc")
    timestamps = df_sorted["timestamp_utc"]
    
    start = timestamps.min()
    end = timestamps.max()
    expected_range = pd.date_range(start=start, end=end, freq="h", tz="UTC")
    
    # Find missing hours
    actual_set = set(timestamps)
    expected_set = set(expected_range)
    missing = sorted(expected_set - actual_set)
    
    return len(missing), missing


def check_nulls(df: pd.DataFrame, value_col: str) -> int:
    """Count null values in the value column."""
    return df[value_col].isna().sum()


def check_range(df: pd.DataFrame, value_col: str) -> tuple[float, float, int]:
    """
    Check value range and count out-of-bounds values.
    
    Returns:
        Tuple of (min_value, max_value, out_of_range_count)
    """
    values = df[value_col].dropna()
    min_val = values.min()
    max_val = values.max()
    
    bounds = VALUE_BOUNDS.get(value_col, (-float("inf"), float("inf")))
    lower, upper = bounds
    
    out_of_range = ((values < lower) | (values > upper)).sum()
    
    return min_val, max_val, out_of_range


def run_qa_checks(
    filepath: Path,
    dataset_name: str,
) -> QAResult:
    """
    Run all QA checks on a single raw CSV file.
    
    Args:
        filepath: Path to raw CSV
        dataset_name: Name identifier for the dataset
        
    Returns:
        QAResult with all check results
    """
    logger.info(f"Running QA checks on {dataset_name}: {filepath}")
    
    df = load_raw_csv(filepath)
    value_col = get_value_column(df)
    
    duplicates = check_duplicates(df)
    gaps, missing_hours = check_gaps(df)
    nulls = check_nulls(df, value_col)
    min_val, max_val, out_of_range = check_range(df, value_col)
    
    start_date = df["timestamp_utc"].min().isoformat()
    end_date = df["timestamp_utc"].max().isoformat()
   
    null_pct = nulls / len(df) * 100 if len(df) > 0 else 0
    
    if duplicates > 0:
        status = "FAIL"
    elif null_pct > 1.0:  # More than 1% nulls is a problem
        status = "FAIL"
    elif nulls > 0 or gaps > 0 or out_of_range > 0:
        status = "WARN"
    else:
        status = "PASS"
    
    result = QAResult(
        dataset=dataset_name,
        filepath=filepath.name,
        total_rows=len(df),
        duplicates=duplicates,
        gaps=gaps,
        missing_hours=missing_hours,
        nulls=nulls,
        min_value=min_val,
        max_value=max_val,
        out_of_range=out_of_range,
        start_date=start_date,
        end_date=end_date,
        status=status,
    )
    
    logger.info(f"  Rows: {result.total_rows}")
    logger.info(f"  Duplicates: {result.duplicates}")
    logger.info(f"  Gaps (missing hours): {result.gaps}")
    logger.info(f"  Nulls: {result.nulls}")
    logger.info(f"  Range: [{result.min_value:.2f}, {result.max_value:.2f}]")
    logger.info(f"  Out of range: {result.out_of_range}")
    logger.info(f"  Status: {result.status}")
    
    return result


def run_all_qa() -> list[QAResult]:
    """
    Run QA checks on all raw CSV files.
    
    Returns:
        List of QAResult objects
    """
    logger.info("=" * 60)
    logger.info("Starting QA checks")
    logger.info("=" * 60)
    
    results = []
    
    dataset_names = {
        "day_ahead_prices": "day_ahead_price",
        "load": "load",
        "wind_onshore": "wind_onshore",
        "wind_offshore": "wind_offshore",
    }
    
    for key, filepath in RAW_FILES.items():
        if not filepath.exists():
            logger.warning(f"File not found: {filepath}")
            continue
        
        dataset_name = dataset_names.get(key, key)
        result = run_qa_checks(filepath, dataset_name)
        results.append(result)
    
    return results


def save_qa_report(results: list[QAResult]) -> Path:
    """
    Save QA results to CSV report.
    
    Returns:
        Path to saved report
    """
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    
    df = pd.DataFrame([r.to_dict() for r in results])
    
    report_path = OUTPUTS_DIR / "qa_report.csv"
    df.to_csv(report_path, index=False)
    logger.info(f"Saved QA report to {report_path}")
    
    return report_path


def save_missing_hours_report(results: list[QAResult]) -> Optional[Path]:
    """
    Save detailed missing hours report if any gaps found.
    
    Returns:
        Path to saved report, or None if no gaps
    """
    missing_data = []
    for r in results:
        for ts in r.missing_hours:
            missing_data.append({
                "dataset": r.dataset,
                "missing_timestamp_utc": ts,
            })
    
    if not missing_data:
        logger.info("No missing hours found across all datasets")
        return None
    
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(missing_data)
    report_path = OUTPUTS_DIR / "qa_missing_hours.csv"
    df.to_csv(report_path, index=False)
    logger.info(f"Saved missing hours report to {report_path}")
    
    return report_path


def print_qa_summary(results: list[QAResult]) -> None:
    """Print human-readable QA summary to console."""
    print("\n" + "=" * 70)
    print("QA SUMMARY")
    print("=" * 70)
    
    for r in results:
        status_icon = {"PASS": "✓", "WARN": "⚠", "FAIL": "✗"}.get(r.status, "?")
        print(f"\n{status_icon} {r.dataset}")
        print(f"  Rows: {r.total_rows:,}")
        print(f"  Date range: {r.start_date[:10]} to {r.end_date[:10]}")
        print(f"  Duplicates: {r.duplicates}")
        print(f"  Missing hours: {len(r.missing_hours)}")
        if r.missing_hours and len(r.missing_hours) <= 10:
            for ts in r.missing_hours:
                print(f"    - {ts}")
        elif r.missing_hours:
            print(f"    (showing first 5 of {len(r.missing_hours)})")
            for ts in r.missing_hours[:5]:
                print(f"    - {ts}")
        print(f"  Nulls: {r.nulls}")
        print(f"  Value range: [{r.min_value:,.2f}, {r.max_value:,.2f}]")
        print(f"  Out of range: {r.out_of_range}")
    
    statuses = [r.status for r in results]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "WARN" in statuses:
        overall = "WARN"
    else:
        overall = "PASS"
    
    print("\n" + "-" * 70)
    print(f"Overall QA Status: {overall}")
    print("=" * 70 + "\n")


def run_qa() -> bool:
    """
    Main entry point: run all QA checks and save reports.
    
    Returns:
        True if all checks pass (PASS or WARN), False if any FAIL
    """
    results = run_all_qa()
    save_qa_report(results)
    save_missing_hours_report(results)
    print_qa_summary(results)
    
    # Return True if no FAIL status
    return all(r.status != "FAIL" for r in results)


if __name__ == "__main__":
    success = run_qa()
    exit(0 if success else 1)

