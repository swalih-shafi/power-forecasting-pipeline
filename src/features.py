"""
Feature engineering for forecasting.

Adds:
- Calendar features (hour, day_of_week, month, weekend)
- Lagged features (prices, load, wind, residual_load)
- Rolling means

Output: data/features/features.parquet
"""
import logging
from pathlib import Path

import pandas as pd
import numpy as np

from src.config import (
    PROCESSED_FILES,
    FEATURES_DIR,
    FEATURE_FILES,
    LOGS_DIR,
)

LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "features.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def load_processed_data() -> pd.DataFrame:
    """Load processed combined dataset."""
    logger.info(f"Loading processed data from {PROCESSED_FILES['combined']}")
    df = pd.read_parquet(PROCESSED_FILES["combined"])
    logger.info(f"Loaded {len(df)} rows")
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add calendar-based features.
    
    - hour (0-23)
    - day_of_week (0=Monday, 6=Sunday)
    - month (1-12)
    - is_weekend (boolean)
    """
    logger.info("Adding calendar features")
    
    df = df.copy()
    
    # Extract from index (timestamp_utc)
    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    
    logger.info("  Added: hour, day_of_week, month, is_weekend")
    
    return df


def add_lagged_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add lagged features for price, load, wind, residual_load.
    
    Lags:
    - 24h (yesterday same hour)
    - 168h (last week same hour)
    - 24h rolling mean (7-day window)
    """
    logger.info("Adding lagged features")
    
    df = df.copy()
    
    # Columns to lag
    lag_cols = ["price_eur_mwh", "load_mw", "total_wind_mw", "residual_load_mw"]
    
    lags = {
        "24h": 24,
        "168h": 168,  # 1 week
    }
    
    for col in lag_cols:
        for lag_name, lag_hours in lags.items():
            new_col = f"{col}_lag_{lag_name}"
            df[new_col] = df[col].shift(lag_hours)
            logger.info(f"  Added: {new_col}")
        
        # Rolling mean (7 days, lagged by 24h to avoid leakage)
        rolling_col = f"{col}_rolling_mean_7d"
        df[rolling_col] = df[col].shift(24).rolling(window=168, min_periods=24).mean()
        logger.info(f"  Added: {rolling_col}")
    
    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add simple interaction features.
    
    - load_wind_ratio = load / total_wind (supply-demand balance)
    """
    logger.info("Adding interaction features")
    
    df = df.copy()
    
    # Load to wind ratio (avoid division by zero)
    df["load_wind_ratio"] = df["load_mw"] / (df["total_wind_mw"] + 1)
    logger.info("  Added: load_wind_ratio")
    
    return df


def drop_warmup_period(df: pd.DataFrame, warmup_days: int = 7) -> pd.DataFrame:
    """
    Drop initial rows where lagged features are NaN (warmup period).
    
    Args:
        df: DataFrame with features
        warmup_days: Number of days to drop from start
        
    Returns:
        DataFrame without warmup period
    """
    warmup_hours = warmup_days * 24
    logger.info(f"Dropping {warmup_hours} hour warmup period ({warmup_days} days)")
    
    df_clean = df.iloc[warmup_hours:].copy()
    
    logger.info(f"Remaining rows: {len(df_clean)}")
    
    return df_clean


def save_features(df: pd.DataFrame) -> Path:
    """Save feature dataset to parquet."""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    
    output_path = FEATURE_FILES["features"]
    df.to_parquet(output_path)
    
    logger.info(f"Saved features to {output_path}")
    return output_path


def print_feature_summary(df: pd.DataFrame) -> None:
    """Print summary of feature dataset."""
    print("\n" + "=" * 70)
    print("FEATURE ENGINEERING SUMMARY")
    print("=" * 70)
    
    print(f"\nTotal rows: {len(df):,}")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    print(f"Total features: {len(df.columns)}")
    
    print("\nFeature categories:")
    
    # group by feature type
    calendar = [c for c in df.columns if c in ["hour", "day_of_week", "month", "is_weekend"]]
    raw = [c for c in df.columns if c in ["price_eur_mwh", "load_mw", "wind_onshore_mw", 
                                           "wind_offshore_mw", "total_wind_mw", "residual_load_mw"]]
    lagged = [c for c in df.columns if "lag" in c]
    rolling = [c for c in df.columns if "rolling" in c]
    interaction = [c for c in df.columns if "ratio" in c]
    
    print(f"  Calendar: {len(calendar)}")
    print(f"  Raw values: {len(raw)}")
    print(f"  Lagged: {len(lagged)}")
    print(f"  Rolling means: {len(rolling)}")
    print(f"  Interactions: {len(interaction)}")
    
    # check for nulls
    null_counts = df.isnull().sum()
    if null_counts.sum() > 0:
        print("\n⚠ Columns with nulls:")
        for col, count in null_counts[null_counts > 0].items():
            pct = 100 * count / len(df)
            print(f"  {col}: {count} ({pct:.2f}%)")
    else:
        print("\n✓ No nulls in feature dataset")
    
    print("\nSample (first 3 rows):")
    print(df.head(3)[["price_eur_mwh", "load_mw", "hour", "day_of_week", 
                      "price_eur_mwh_lag_24h", "price_eur_mwh_lag_168h"]].to_string())
    
    print("\n" + "=" * 70 + "\n")


def run_feature_engineering() -> pd.DataFrame:
    """
    Main entry point: load data, add features, save.
    
    Returns:
        Feature DataFrame
    """
    logger.info("=" * 60)
    logger.info("Starting feature engineering")
    logger.info("=" * 60)
    
    df = load_processed_data()
    
    df = add_calendar_features(df)
    df = add_lagged_features(df)
    df = add_interaction_features(df)
    
    df = drop_warmup_period(df, warmup_days=7)
    
    save_features(df)
    
    print_feature_summary(df)
    
    logger.info("=" * 60)
    logger.info("Feature engineering complete")
    logger.info("=" * 60)
    
    return df


if __name__ == "__main__":
    run_feature_engineering()

