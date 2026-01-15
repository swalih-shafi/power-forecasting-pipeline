"""
Visualization utilities for forecasting results.
"""
import logging
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import OUTPUTS_DIR, SUPPORTING_DIR, LOGS_DIR

LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (14, 8)


def plot_forecast_comparison(
    results: pd.DataFrame,
    days: int = 7,
    save_path: Path = None,
) -> None:
    """
    Plot actual vs forecasted prices for a sample period.
    
    Args:
        results: DataFrame with timestamp, actual, baseline, lgbm (and optionally ridge, ensemble)
        days: Number of days to plot
        save_path: Path to save figure (default: outputs/forecast_plot.png)
    """
    if save_path is None:
        SUPPORTING_DIR.mkdir(parents=True, exist_ok=True)
        save_path = SUPPORTING_DIR / "forecast_plot.png"
    
    results = results.copy()
    results["timestamp"] = pd.to_datetime(results["timestamp"])
    results = results.sort_values("timestamp")
    
    cutoff = results["timestamp"].max() - pd.Timedelta(days=days)
    plot_data = results[results["timestamp"] >= cutoff]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    ax1.plot(plot_data["timestamp"], plot_data["actual"], 
             label="Actual", linewidth=2, color="black", alpha=0.8)
    ax1.plot(plot_data["timestamp"], plot_data["baseline"], 
             label="Baseline (Last Week)", linewidth=1.5, 
             color="orange", alpha=0.7, linestyle="--")
    ax1.plot(plot_data["timestamp"], plot_data["lgbm"], 
             label="LightGBM", linewidth=1.5, 
             color="blue", alpha=0.7)
    
    ax1.set_xlabel("Date", fontsize=12)
    ax1.set_ylabel("Price (EUR/MWh)", fontsize=12)
    ax1.set_title(f"Day-Ahead Price Forecast (Last {days} Days)", fontsize=14, fontweight="bold")
    ax1.legend(loc="best", fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    baseline_error = plot_data["actual"] - plot_data["baseline"]
    lgbm_error = plot_data["actual"] - plot_data["lgbm"]
    
    ax2.plot(plot_data["timestamp"], baseline_error, 
             label="Baseline Error", linewidth=1, 
             color="orange", alpha=0.7)
    ax2.plot(plot_data["timestamp"], lgbm_error, 
             label="LightGBM Error", linewidth=1, 
             color="blue", alpha=0.7)
    ax2.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
    
    ax2.set_xlabel("Date", fontsize=12)
    ax2.set_ylabel("Forecast Error (EUR/MWh)", fontsize=12)
    ax2.set_title("Forecast Errors", fontsize=14, fontweight="bold")
    ax2.legend(loc="best", fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved forecast plot to {save_path}")
    plt.close()


def plot_hourly_performance(
    hourly_metrics: pd.DataFrame,
    save_path: Path = None,
) -> None:
    """
    Plot MAE by hour of day.
    
    Args:
        hourly_metrics: DataFrame with hour, baseline_mae, lgbm_mae (and optionally ensemble_mae)
        save_path: Path to save figure
    """
    if save_path is None:
        SUPPORTING_DIR.mkdir(parents=True, exist_ok=True)
        save_path = SUPPORTING_DIR / "hourly_performance.png"
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = hourly_metrics["hour"]
    ax.plot(x, hourly_metrics["baseline_mae"], 
            marker="o", label="Baseline", linewidth=2, color="orange")
    ax.plot(x, hourly_metrics["lgbm_mae"], 
            marker="s", label="LightGBM", linewidth=2, color="blue")
    
    ax.set_xlabel("Hour of Day", fontsize=12)
    ax.set_ylabel("MAE (EUR/MWh)", fontsize=12)
    ax.set_title("Forecast Performance by Hour", fontsize=14, fontweight="bold")
    ax.set_xticks(range(0, 24))
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved hourly performance plot to {save_path}")
    plt.close()


def create_all_plots() -> None:
    """Create all visualization plots."""
    logger.info("Creating visualizations")
    
    results = pd.read_csv(SUPPORTING_DIR / "forecast_results.csv")
    hourly_metrics = pd.read_csv(SUPPORTING_DIR / "hourly_metrics.csv")

    plot_forecast_comparison(results, days=7)
    plot_hourly_performance(hourly_metrics)
    
    logger.info("All visualizations created")


if __name__ == "__main__":
    create_all_plots()

