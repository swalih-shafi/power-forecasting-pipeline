"""
Data ingestion from ENTSO-E Transparency Platform.

Handles:
- Day-Ahead prices (DE-LU)
- Load actual (DE-LU)
- Wind generation: onshore and offshore

Raw CSV Schema:
- Each row = one physical delivery hour
- Timestamps: both local (Europe/Berlin) and UTC
- Includes metadata columns (timezone, bidding_zone, unit, dataset, source)
"""
import logging
import time
from datetime import datetime, timedelta
from functools import wraps
from pathlib import Path
from typing import Optional, Callable

import pandas as pd
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError
import requests

from src.config import (
    ENTSOE_API_KEY,
    BIDDING_ZONE,
    TIMEZONE,
    HISTORY_DAYS,
    RAW_DIR,
    RAW_FILES,
    LOGS_DIR,
)

# Setup logging
LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "ingestion.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def retry_with_backoff(
    max_retries: int = 5,
    base_delay: float = 10.0,
    max_delay: float = 120.0,
    exceptions: tuple = (requests.exceptions.HTTPError,),
):
    """
    Retry decorator with exponential backoff.
    
    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay in seconds
        max_delay: Maximum delay between retries
        exceptions: Tuple of exceptions to catch
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        # Check for 503 specifically
                        if "503" in str(e) or "Service Temporarily Unavailable" in str(e):
                            delay = min(base_delay * (2 ** attempt), max_delay)
                            logger.warning(
                                f"API temporarily unavailable (attempt {attempt + 1}/{max_retries + 1}). "
                                f"Retrying in {delay:.0f}s..."
                            )
                            time.sleep(delay)
                        else:
                            raise
                    else:
                        logger.error(f"Max retries ({max_retries}) exceeded for {func.__name__}")
                        raise
            raise last_exception
        return wrapper
    return decorator


SOURCE = "ENTSO-E"
BIDDING_ZONE_LABEL = "DE-LU"


def get_client() -> EntsoePandasClient:
    """Initialize ENTSO-E client with API key."""
    if not ENTSOE_API_KEY:
        raise ValueError(
            "ENTSOE_API_KEY not found. Please set it in .env file."
        )
    return EntsoePandasClient(api_key=ENTSOE_API_KEY)


def get_date_range(
    end_date: Optional[datetime] = None,
    days: int = HISTORY_DAYS,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """
    Get date range for data ingestion.
    
    Args:
        end_date: End date (default: today)
        days: Number of days to look back
        
    Returns:
        Tuple of (start, end) as timezone-aware timestamps in Europe/Berlin
    """
    if end_date is None:
        end_date = datetime.now()
    
    # Create timezone-aware timestamps
    end = pd.Timestamp(end_date, tz=TIMEZONE).normalize() + timedelta(days=1)
    start = end - timedelta(days=days)
    
    return start, end


def resample_to_hourly(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """
    Resample sub-hourly data to hourly by taking the mean.
    
    ENTSO-E data may be 15-minute or hourly depending on the period.
    We standardize to hourly for consistency.
    """
    if df.empty:
        return df
    
    ts = pd.to_datetime(df["timestamp"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")
    else:
        ts = ts.dt.tz_convert("UTC")
    df = df.copy()
    df["timestamp"] = ts
    df = df.set_index("timestamp")
    
    # resample to hourly, taking mean of values
    df_hourly = df[[value_col]].resample("h").mean()

    df_hourly = df_hourly.reset_index()
    
    return df_hourly


def format_raw_dataframe(
    df: pd.DataFrame,
    value_col: str,
    unit: str,
    dataset: str,
) -> pd.DataFrame:
    """
    Format DataFrame to match raw CSV schema.
    
    Adds metadata columns and converts timestamps.
    
    Schema columns:
    - timestamp_local: ISO datetime string (Europe/Berlin)
    - timezone: "Europe/Berlin"
    - timestamp_utc: datetime (UTC)
    - bidding_zone: "DE-LU"
    - {value_col}: float (the actual data value)
    - unit: "EUR/MWh" or "MW"
    - dataset: identifier string
    - source: "ENTSO-E"
    """
    if df.empty:
        return df
    
    if "timestamp" not in df.columns:
        raise ValueError("DataFrame must have 'timestamp' column")
    
    ts = pd.to_datetime(df["timestamp"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(TIMEZONE)
    else:
        ts = ts.dt.tz_convert(TIMEZONE)
    
    result = pd.DataFrame({
        "timestamp_local": ts.dt.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "timezone": TIMEZONE,
        "timestamp_utc": ts.dt.tz_convert("UTC"),
        "bidding_zone": BIDDING_ZONE_LABEL,
        value_col: df[value_col].values,
        "unit": unit,
        "dataset": dataset,
        "source": SOURCE,
    })
    
    # Sort by UTC timestamp
    result = result.sort_values("timestamp_utc").reset_index(drop=True)
    
    return result


@retry_with_backoff(max_retries=5, base_delay=15.0)
def fetch_day_ahead_prices(
    client: EntsoePandasClient,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """
    Fetch Day-Ahead prices for DE-LU bidding zone.
    
    Returns DataFrame with schema:
    timestamp_local, timezone, timestamp_utc, bidding_zone, 
    price_eur_mwh, unit, dataset, source
    """
    logger.info(f"Fetching Day-Ahead prices from {start} to {end}")
    
    try:
        prices = client.query_day_ahead_prices(
            country_code=BIDDING_ZONE,
            start=start,
            end=end,
        )
        
        df = prices.to_frame(name="price_eur_mwh")
        df.index.name = "timestamp"
        df = df.reset_index()
        
        logger.info(f"Fetched {len(df)} raw price records")
        
        df = resample_to_hourly(df, "price_eur_mwh")
        logger.info(f"Resampled to {len(df)} hourly records")
        
        df = format_raw_dataframe(
            df,
            value_col="price_eur_mwh",
            unit="EUR/MWh",
            dataset="day_ahead_price",
        )
        
        return df
        
    except NoMatchingDataError as e:
        logger.error(f"No price data found: {e}")
        raise
    except Exception as e:
        logger.error(f"Error fetching prices: {e}")
        raise


@retry_with_backoff(max_retries=5, base_delay=15.0)
def fetch_load(
    client: EntsoePandasClient,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """
    Fetch actual load for DE-LU bidding zone.
    
    Returns DataFrame with schema:
    timestamp_local, timezone, timestamp_utc, bidding_zone,
    load_mw, unit, dataset, source
    """
    logger.info(f"Fetching load data from {start} to {end}")
    
    try:
        load = client.query_load(
            country_code=BIDDING_ZONE,
            start=start,
            end=end,
        )
        
        if isinstance(load, pd.DataFrame):
            if "Actual Load" in load.columns:
                load = load["Actual Load"]
            else:
                load = load.iloc[:, 0]
        
        df = load.to_frame(name="load_mw")
        df.index.name = "timestamp"
        df = df.reset_index()
        
        logger.info(f"Fetched {len(df)} raw load records")
        
        # Resample to hourly
        df = resample_to_hourly(df, "load_mw")
        logger.info(f"Resampled to {len(df)} hourly records")
        
        df = format_raw_dataframe(
            df,
            value_col="load_mw",
            unit="MW",
            dataset="load",
        )
        
        return df
        
    except NoMatchingDataError as e:
        logger.error(f"No load data found: {e}")
        raise
    except Exception as e:
        logger.error(f"Error fetching load: {e}")
        raise


@retry_with_backoff(max_retries=5, base_delay=15.0)
def fetch_wind_generation(
    client: EntsoePandasClient,
    start: pd.Timestamp,
    end: pd.Timestamp,
    wind_type: str = "onshore",
) -> pd.DataFrame:
    """
    Fetch wind generation for DE-LU bidding zone.
    
    Args:
        client: ENTSO-E client
        start: Start timestamp
        end: End timestamp
        wind_type: 'onshore' or 'offshore'
        
    Returns DataFrame with schema:
    timestamp_local, timezone, timestamp_utc, bidding_zone,
    wind_{type}_mw, unit, dataset, source
    """
    logger.info(f"Fetching {wind_type} wind generation from {start} to {end}")
    
    try:
        generation = client.query_generation(
            country_code=BIDDING_ZONE,
            start=start,
            end=end,
            psr_type=None,
        )
        
        if wind_type == "onshore":
            col_patterns = ["Wind Onshore", "B19"]
        else:
            col_patterns = ["Wind Offshore", "B18"]
        
        wind_col = None
        for col in generation.columns:
            col_str = str(col)
            if any(pattern.lower() in col_str.lower() for pattern in col_patterns):
                wind_col = col
                break
        
        if wind_col is None:
            logger.warning(f"Available columns: {generation.columns.tolist()}")
            raise ValueError(f"Could not find {wind_type} wind column")
        
        wind = generation[wind_col]
        value_col = f"wind_{wind_type}_mw"
        
        df = wind.to_frame(name=value_col)
        df.index.name = "timestamp"
        df = df.reset_index()
        
        logger.info(f"Fetched {len(df)} raw {wind_type} wind records")
        
        df = resample_to_hourly(df, value_col)
        logger.info(f"Resampled to {len(df)} hourly records")
        
        df = format_raw_dataframe(
            df,
            value_col=value_col,
            unit="MW",
            dataset=f"wind_{wind_type}",
        )
        
        return df
        
    except NoMatchingDataError as e:
        logger.error(f"No {wind_type} wind data found: {e}")
        raise
    except Exception as e:
        logger.error(f"Error fetching {wind_type} wind: {e}")
        raise


def save_raw_data(df: pd.DataFrame, filepath: Path) -> None:
    """Save DataFrame to CSV file (raw data for human readability)."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False)
    logger.info(f"Saved {len(df)} records to {filepath}")


def check_data_is_current(end_date: Optional[datetime] = None) -> bool:
    """
    Check if raw data files exist and contain data up to today.
    
    Only skips fetch if end_date is today (or None, which defaults to today).
    For historical runs (end_date in the past), always fetch.
    
    Returns:
        True if data is current and fetch can be skipped, False otherwise.
    """
    if end_date is None:
        target_date = datetime.now().date()
    else:
        target_date = end_date.date()
    
    today = datetime.now().date()
    
    if target_date != today:
        logger.info(f"Running for historical date {target_date}, will fetch fresh data")
        return False
    
    for name, filepath in RAW_FILES.items():
        if not filepath.exists():
            logger.info(f"Raw file missing: {filepath.name}, will fetch")
            return False
    
    try:
        for name, filepath in RAW_FILES.items():
            df = pd.read_csv(filepath)
            df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
            max_date = df["timestamp_utc"].max().date()
            
            if max_date < today:
                logger.info(f"{name} outdated (latest: {max_date}, need: {today}), will fetch all")
                return False
        
        logger.info(f"All data files current for {today}, skipping fetch")
        return True
    except Exception as e:
        logger.warning(f"Could not check data currency: {e}, will fetch")
        return False


def run_ingestion(
    end_date: Optional[datetime] = None,
    days: int = HISTORY_DAYS,
    force_fetch: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Run full data ingestion pipeline.
    
    Args:
        end_date: End date for data (default: today)
        days: Number of days to fetch (default: HISTORY_DAYS from config)
        force_fetch: If True, always fetch even if data is current
        
    Returns:
        Dictionary of DataFrames with raw data
    """
    logger.info("=" * 60)
    logger.info("Starting data ingestion")
    logger.info(f"History period: {days} days")
    logger.info("=" * 60)
    
    # Check if we can skip fetching entirely (only for today's run, not historical)
    if not force_fetch and check_data_is_current(end_date):
        logger.info("Using existing data files (already current for today)")
        results = {}
        for name, filepath in RAW_FILES.items():
            df = pd.read_csv(filepath)
            df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
            results[name] = df
            logger.info(f"Loaded {len(df)} records from {filepath.name}")
        logger.info("=" * 60)
        logger.info("Data ingestion complete (cached)")
        logger.info("=" * 60)
        return results
    
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Determine which files need fetching (for today's runs only)
    today = datetime.now().date()
    target_date = end_date.date() if end_date else today
    files_to_skip = set()
    
    if not force_fetch and target_date == today:
        for name, filepath in RAW_FILES.items():
            if filepath.exists():
                try:
                    df = pd.read_csv(filepath)
                    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
                    if df["timestamp_utc"].max().date() >= today:
                        files_to_skip.add(name)
                        logger.info(f"{name} already current, will skip fetch")
                except Exception:
                    pass
    
    client = get_client()
    
    start, end = get_date_range(end_date, days)
    logger.info(f"Date range: {start} to {end}")
    
    results = {}
    
    # Fetch Day-Ahead prices
    if "day_ahead_prices" in files_to_skip:
        prices_df = pd.read_csv(RAW_FILES["day_ahead_prices"])
        prices_df["timestamp_utc"] = pd.to_datetime(prices_df["timestamp_utc"], utc=True)
        results["day_ahead_prices"] = prices_df
        logger.info(f"Loaded {len(prices_df)} cached price records")
    else:
        try:
            prices_df = fetch_day_ahead_prices(client, start, end)
            save_raw_data(prices_df, RAW_FILES["day_ahead_prices"])
            results["day_ahead_prices"] = prices_df
        except Exception as e:
            logger.error(f"Failed to fetch prices: {e}")
            raise
    
    # Fetch load
    if "load" in files_to_skip:
        load_df = pd.read_csv(RAW_FILES["load"])
        load_df["timestamp_utc"] = pd.to_datetime(load_df["timestamp_utc"], utc=True)
        results["load"] = load_df
        logger.info(f"Loaded {len(load_df)} cached load records")
    else:
        try:
            load_df = fetch_load(client, start, end)
            save_raw_data(load_df, RAW_FILES["load"])
            results["load"] = load_df
        except Exception as e:
            logger.error(f"Failed to fetch load: {e}")
            raise
    
    # Fetch wind onshore
    if "wind_onshore" in files_to_skip:
        wind_onshore_df = pd.read_csv(RAW_FILES["wind_onshore"])
        wind_onshore_df["timestamp_utc"] = pd.to_datetime(wind_onshore_df["timestamp_utc"], utc=True)
        results["wind_onshore"] = wind_onshore_df
        logger.info(f"Loaded {len(wind_onshore_df)} cached onshore wind records")
    else:
        try:
            wind_onshore_df = fetch_wind_generation(client, start, end, "onshore")
            save_raw_data(wind_onshore_df, RAW_FILES["wind_onshore"])
            results["wind_onshore"] = wind_onshore_df
        except Exception as e:
            logger.error(f"Failed to fetch onshore wind: {e}")
            raise
    
    # Fetch wind offshore
    if "wind_offshore" in files_to_skip:
        wind_offshore_df = pd.read_csv(RAW_FILES["wind_offshore"])
        wind_offshore_df["timestamp_utc"] = pd.to_datetime(wind_offshore_df["timestamp_utc"], utc=True)
        results["wind_offshore"] = wind_offshore_df
        logger.info(f"Loaded {len(wind_offshore_df)} cached offshore wind records")
    else:
        try:
            wind_offshore_df = fetch_wind_generation(client, start, end, "offshore")
            save_raw_data(wind_offshore_df, RAW_FILES["wind_offshore"])
            results["wind_offshore"] = wind_offshore_df
        except Exception as e:
            logger.error(f"Failed to fetch offshore wind: {e}")
            raise
    
    logger.info("=" * 60)
    logger.info("Data ingestion complete")
    logger.info("=" * 60)
    
    for name, df in results.items():
        ts_min = df["timestamp_utc"].min()
        ts_max = df["timestamp_utc"].max()
        logger.info(f"{name}: {len(df)} hourly records, {ts_min} to {ts_max}")
    
    return results


if __name__ == "__main__":
    run_ingestion()
