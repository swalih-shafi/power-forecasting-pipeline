"""
Configuration for the FPV pipeline.
"""
from datetime import datetime, timedelta
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

# API Configuration
ENTSOE_API_KEY = os.getenv("ENTSOE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# market configuration
BIDDING_ZONE = "DE_LU"  # Germany-Luxembourg bidding zone
TIMEZONE = "Europe/Berlin"

# time configuration
HISTORY_DAYS = 365  # 1 year 
TEST_DAYS = 14  # last 2 weeks

# paths
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"
OUTPUTS_DIR = ROOT_DIR / "outputs"
SUPPORTING_DIR = OUTPUTS_DIR / "supporting"
ARCHIVES_DIR = ROOT_DIR / "archives"
LOGS_DIR = ROOT_DIR / "logs"

# run date configuration
RUN_DATE = datetime.now().strftime("%Y-%m-%d")

# data files
# raw data in CSV for human readability
RAW_FILES = {
    "day_ahead_prices": RAW_DIR / "da_prices_de_lu.csv",
    "load": RAW_DIR / "load_de_lu.csv",
    "wind_onshore": RAW_DIR / "wind_onshore_de_lu.csv",
    "wind_offshore": RAW_DIR / "wind_offshore_de_lu.csv",
}

# processed data in parquet for efficiency
PROCESSED_FILES = {
    "prices": PROCESSED_DIR / "prices.parquet",
    "load": PROCESSED_DIR / "load.parquet",
    "wind": PROCESSED_DIR / "wind.parquet",
    "combined": PROCESSED_DIR / "combined.parquet",
}

FEATURE_FILES = {
    "features": FEATURES_DIR / "features.parquet",
}

# ENTSO-E data type mappings
PSR_TYPES = {
    "wind_onshore": "B19",
    "wind_offshore": "B18",
}

# model configuration
FORECAST_HORIZON_HOURS = 24
VALIDATION_WINDOW_DAYS = 30  # Retrain every 30 days
MIN_TRAIN_DAYS = 180

# german power market hours
PEAK_HOURS = list(range(8, 20))  # 08:00 to 19:00

# signal generation thresholds
# all values in EUR/MWh
BIAS_LONG_THRESHOLD = 2.0
BIAS_SHORT_THRESHOLD = -2.0
SHAPE_ELEVATED_THRESHOLD = 5.0
SHAPE_COMPRESSED_THRESHOLD = 2.0
CONFIDENCE_HIGH_MAE = 15.0
CONFIDENCE_MEDIUM_MAE = 30.0

# trading signal thresholds
TRADING_EDGE_THRESHOLD = 5.0
INVALIDATION_DEVIATION = 50.0
INVALIDATION_CONSECUTIVE_DAYS = 3

