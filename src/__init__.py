# FPV - Fair Price Value Pipeline
"""
German Power Fair Value Pipeline.

Modules:
- config: Configuration and paths
- ingestion: ENTSO-E data ingestion
- processing: Data joining and derived columns
- features: Feature engineering
- models: Forecasting models with walk-forward validation
- qa: Data quality checks
- curve: DA to curve translation
- curve_forecast: Forward price forecasting for curve translation
- commentary: LLM-driven market commentary
- visualization: Plotting utilities
- archive: Output retention and archiving
"""

from src.config import (
    BIDDING_ZONE,
    TIMEZONE,
    HISTORY_DAYS,
    TEST_DAYS,
    RUN_DATE,
)
from src.ingestion import run_ingestion
from src.processing import run_processing
from src.features import run_feature_engineering
from src.models import run_forecasting
from src.qa import run_qa
from src.curve import run_curve_translation
from src.commentary import run_commentary_generation
from src.visualization import create_all_plots
from src.report import generate_all_deliverables
from src.archive import enforce_retention_policy

__all__ = [
    "BIDDING_ZONE",
    "TIMEZONE",
    "HISTORY_DAYS",
    "TEST_DAYS",
    "RUN_DATE",
    "run_ingestion",
    "run_processing",
    "run_feature_engineering",
    "run_forecasting",
    "run_qa",
    "run_curve_translation",
    "run_commentary_generation",
    "create_all_plots",
    "generate_all_deliverables",
    "enforce_retention_policy",
]

