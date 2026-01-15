"""
Daily Trading Report Generator.

Creates a single-page PDF deliverable with:
1. Executive Summary (fair values, bias, confidence)
2. Key plot (forecast vs actual)
3. Prompt curve translation table with shape
4. AI-generated commentary

Output: outputs/daily_forecast_YYYY-MM-DD.pdf
"""
import logging
import textwrap
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patches as mpatches

from src.config import (
    OUTPUTS_DIR,
    SUPPORTING_DIR,
    LOGS_DIR,
    PEAK_HOURS,
    BIAS_LONG_THRESHOLD,
    BIAS_SHORT_THRESHOLD,
    SHAPE_ELEVATED_THRESHOLD,
    SHAPE_COMPRESSED_THRESHOLD,
    CONFIDENCE_HIGH_MAE,
    CONFIDENCE_MEDIUM_MAE,
)

LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_report_data() -> dict:
    """Load all data needed for the report."""
    data = {}
    
    # Curve fair values
    curve_path = OUTPUTS_DIR / "curve_fair_values.csv"
    if curve_path.exists():
        data["curve_fv"] = pd.read_csv(curve_path)
    
    # Model metrics
    metrics_path = OUTPUTS_DIR / "model_metrics.csv"
    if metrics_path.exists():
        data["metrics"] = pd.read_csv(metrics_path)
    
    # Forecast results
    forecast_path = SUPPORTING_DIR / "forecast_results.csv"
    if forecast_path.exists():
        df = pd.read_csv(forecast_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        data["forecasts"] = df
    
    # Commentary
    commentary_path = SUPPORTING_DIR / "market_commentary.txt"
    if commentary_path.exists():
        data["commentary"] = commentary_path.read_text(encoding="utf-8").strip()
    
    # Hourly metrics
    hourly_path = SUPPORTING_DIR / "hourly_metrics.csv"
    if hourly_path.exists():
        data["hourly_metrics"] = pd.read_csv(hourly_path)
    
    # Load plot images
    forecast_plot_path = SUPPORTING_DIR / "forecast_plot.png"
    if forecast_plot_path.exists():
        data["forecast_plot_path"] = forecast_plot_path
    
    hourly_plot_path = SUPPORTING_DIR / "hourly_performance.png"
    if hourly_plot_path.exists():
        data["hourly_plot_path"] = hourly_plot_path
    
    # Invalidation status
    invalidation_path = SUPPORTING_DIR / "invalidation_status.csv"
    if invalidation_path.exists():
        try:
            inv_df = pd.read_csv(invalidation_path)
            if len(inv_df) > 0:
                data["invalidation_status"] = inv_df.iloc[0].to_dict()
        except Exception:
            pass
    
    return data


def calculate_shape_values(forecasts: pd.DataFrame) -> dict:
    """
    Calculate peak vs baseload shape from forecast data.
    
    Peak hours: 8-19 (German standard)
    Baseload: all 24 hours
    """
    if forecasts is None or len(forecasts) == 0:
        return None
    
    df = forecasts.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["is_weekday"] = df["timestamp"].dt.dayofweek < 5
    
    # Peak = hours 8-19 on weekdays
    peak_mask = df["hour"].isin(PEAK_HOURS) & df["is_weekday"]
    
    baseload_actual = df["actual"].mean()
    baseload_forecast = df["lgbm"].mean()
    
    peak_actual = df.loc[peak_mask, "actual"].mean() if peak_mask.any() else np.nan
    peak_forecast = df.loc[peak_mask, "lgbm"].mean() if peak_mask.any() else np.nan
    
    return {
        "baseload_actual": baseload_actual,
        "baseload_forecast": baseload_forecast,
        "peak_actual": peak_actual,
        "peak_forecast": peak_forecast,
        "shape_actual": peak_actual - baseload_actual if not np.isnan(peak_actual) else np.nan,
        "shape_forecast": peak_forecast - baseload_forecast if not np.isnan(peak_forecast) else np.nan,
    }


def determine_bias(forecast_fv: float, baseline_fv: float = None) -> str:
    """
    Determine directional bias based on model FV vs baseline FV.
    
    Logic:
    - If model predicts higher than baseline → Long (bullish)
    - If model predicts lower than baseline → Short (bearish)
    - Otherwise → Neutral
    
    Thresholds from config.py.
    """
    if baseline_fv is None or np.isnan(baseline_fv):
        return "—"
    diff = forecast_fv - baseline_fv
    if diff > BIAS_LONG_THRESHOLD:
        return "Long"
    elif diff < BIAS_SHORT_THRESHOLD:
        return "Short"
    return "Neutral"


def determine_confidence(mae: float) -> str:
    """
    Determine confidence level based on model MAE performance.
    
    Thresholds from config.py.
    """
    if mae < CONFIDENCE_HIGH_MAE:
        return "High"
    elif mae < CONFIDENCE_MEDIUM_MAE:
        return "Medium"
    return "Low"


def determine_shape_bias(shape_val: float) -> str:
    """
    Determine shape bias based on peak-baseload spread.
    
    Logic:
    - High shape (peak >> baseload) → Elevated (peak hours expensive)
    - Low shape (peak ≈ baseload) → Compressed (flat profile)
    - Normal → typical spread
    
    Thresholds from config.py.
    """
    if np.isnan(shape_val):
        return "—"
    if shape_val > SHAPE_ELEVATED_THRESHOLD:
        return "Elevated"
    elif shape_val < SHAPE_COMPRESSED_THRESHOLD:
        return "Compressed"
    return "Normal"


def generate_pdf_report(as_of_date: datetime = None) -> Path:
    """
    Generate a 2-page PDF trading report.
    
    Page 1: Executive summary, curve table, commentary
    Page 2: Both forecast plots
    
    Returns:
        Path to generated PDF
    """
    if as_of_date is None:
        as_of_date = datetime.now()
    
    date_str = as_of_date.strftime("%Y-%m-%d")
    pdf_path = OUTPUTS_DIR / f"daily_forecast_{date_str}.pdf"
    
    logger.info(f"Generating daily report for {date_str}")
    
    data = load_report_data()
    
    curve_fv = data.get("curve_fv")
    metrics = data.get("metrics")
    forecasts = data.get("forecasts")
    commentary = data.get("commentary", "Commentary not available.")
    hourly_metrics = data.get("hourly_metrics")
    
    week_fv = None
    month_fv = None
    shape_fv = None
    if curve_fv is not None and len(curve_fv) > 0:
        week_row = curve_fv[curve_fv["period"] == "next_week"]
        month_row = curve_fv[curve_fv["period"] == "next_month"]
        peak_row = curve_fv[curve_fv["period"] == "next_week_peak"]
        if len(week_row) > 0:
            week_fv = week_row["fv_lgbm"].values[0]
        if len(month_row) > 0:
            month_fv = month_row["fv_lgbm"].values[0]
        if len(peak_row) > 0 and "fv_shape" in peak_row.columns:
            shape_fv = peak_row["fv_shape"].values[0]
    
    lgbm_mae = None
    baseline_mae = None
    if metrics is not None:
        lgbm_row = metrics[metrics["model"] == "lgbm"]
        baseline_row = metrics[metrics["model"] == "baseline"]
        if len(lgbm_row) > 0:
            lgbm_mae = lgbm_row["mae"].values[0]
        if len(baseline_row) > 0:
            baseline_mae = baseline_row["mae"].values[0]
    
    # Calculate shape from forecasts if not in curve_fv
    shape_data = calculate_shape_values(forecasts) if forecasts is not None else None
    if shape_fv is None and shape_data:
        shape_fv = shape_data.get("shape_forecast")
    
    confidence = determine_confidence(lgbm_mae) if lgbm_mae else "—"
    
    # Get baseline FVs for bias calculation
    week_baseline_fv = None
    month_baseline_fv = None
    if curve_fv is not None and len(curve_fv) > 0:
        week_row = curve_fv[curve_fv["period"] == "next_week"]
        month_row = curve_fv[curve_fv["period"] == "next_month"]
        if len(week_row) > 0 and "fv_baseline" in week_row.columns:
            week_baseline_fv = week_row["fv_baseline"].values[0]
        if len(month_row) > 0 and "fv_baseline" in month_row.columns:
            month_baseline_fv = month_row["fv_baseline"].values[0]
    
    with PdfPages(pdf_path) as pdf:
        # ===== PAGE 1 =====
        fig1 = plt.figure(figsize=(8.5, 11))
        gs1 = fig1.add_gridspec(4, 1, height_ratios=[1.3, 1.0, 1.3, 0.9], 
                                hspace=0.5, left=0.08, right=0.92, top=0.94, bottom=0.04)
        
        # --- Section 1: Executive Summary ---
        ax_header = fig1.add_subplot(gs1[0])
        ax_header.axis('off')
        
        ax_header.text(0.5, 0.95, "Daily Fair Value — DE Power", 
                       fontsize=18, fontweight='bold', ha='center', va='top',
                       transform=ax_header.transAxes)
        ax_header.text(0.5, 0.82, f"As of {date_str}", 
                       fontsize=11, ha='center', va='top', color='gray',
                       transform=ax_header.transAxes)
        
        # Summary box
        summary_lines = []
        if week_fv:
            week_bias = determine_bias(week_fv, week_baseline_fv)
            summary_lines.append(f"Next-week baseload FV: €{week_fv:.1f}/MWh  [{week_bias}]")
        if month_fv:
            month_bias = determine_bias(month_fv, month_baseline_fv)
            summary_lines.append(f"Next-month baseload FV: €{month_fv:.1f}/MWh  [{month_bias}]")
        if shape_fv and not np.isnan(shape_fv):
            shape_bias = determine_shape_bias(shape_fv)
            summary_lines.append(f"Peak shape: €{shape_fv:.1f}/MWh  [{shape_bias}]")
        summary_lines.append(f"Model confidence: {confidence}")
        
        inv_status = data.get("invalidation_status", {})
        if inv_status:
            validity = inv_status.get("status", "VALID")
            if validity == "VALID":
                summary_lines.append(f"Signal status: VALID")
            else:
                summary_lines.append(f"Signal status: INVALIDATED - check model")
        
        summary_str = "\n".join(summary_lines)
        ax_header.text(0.5, 0.55, summary_str, fontsize=12, ha='center', va='top',
                       transform=ax_header.transAxes, family='monospace',
                       bbox=dict(boxstyle='round', facecolor='#e8f4f8', alpha=0.9, pad=0.8))
        
        # --- Section 2: Curve Translation Table ---
        ax_table = fig1.add_subplot(gs1[1])
        ax_table.axis('off')
        ax_table.text(0.5, 1.0, "Prompt Curve Translation", fontsize=13, fontweight='bold',
                      ha='center', va='top', transform=ax_table.transAxes)
        
        table_data = [["Period", "Fair Value", "Bias", "Invalidation"]]
        if week_fv:
            week_bias = determine_bias(week_fv, week_baseline_fv)
            table_data.append(["Next Week BL", f"€{week_fv:.1f}", week_bias, "Wind surge >30%"])
        if month_fv:
            month_bias = determine_bias(month_fv, month_baseline_fv)
            table_data.append(["Next Month BL", f"€{month_fv:.1f}", month_bias, "Demand shock"])
        if shape_fv and not np.isnan(shape_fv):
            shape_bias = determine_shape_bias(shape_fv)
            table_data.append(["Shape (Pk-BL)", f"€{shape_fv:.1f}", shape_bias, "Solar surge"])
        
        if len(table_data) > 1:
            table = ax_table.table(cellText=table_data[1:], colLabels=table_data[0],
                                   loc='center', cellLoc='center',
                                   colWidths=[0.22, 0.18, 0.18, 0.32])
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 1.8)
            for j in range(len(table_data[0])):
                table[(0, j)].set_facecolor('#2563eb')
                table[(0, j)].set_text_props(color='white', fontweight='bold')
        
        # --- Section 3: AI Commentary ---
        ax_comment = fig1.add_subplot(gs1[2])
        ax_comment.axis('off')
        ax_comment.text(0.5, 0.95, "Trading Note", fontsize=13, fontweight='bold',
                        ha='center', va='top', transform=ax_comment.transAxes)
        
        wrapped_commentary = "\n".join(textwrap.wrap(commentary, width=85))
        ax_comment.text(0.5, 0.78, wrapped_commentary, fontsize=10.5, ha='center', va='top',
                        transform=ax_comment.transAxes,
                        bbox=dict(boxstyle='round', facecolor='#fafafa', alpha=0.9, pad=1.2),
                        multialignment='center', linespacing=1.3)
        
        # --- Section 4: Data Sources ---
        ax_sources = fig1.add_subplot(gs1[3])
        ax_sources.axis('off')
        ax_sources.text(0.5, 0.98, "Data Sources", fontsize=11, fontweight='bold',
                        ha='center', va='top', transform=ax_sources.transAxes)
        
        sources_data = [
            ["Component", "Source File"],
            ["Fair Values", "curve_fair_values.csv"],
            ["Trading Note", "market_commentary.txt"],
            ["Forecast Results", "forecast_results.csv"],
            ["Model Metrics", "model_metrics.csv"],
        ]
        
        sources_table = ax_sources.table(cellText=sources_data[1:], colLabels=sources_data[0],
                                         loc='center', cellLoc='left',
                                         colWidths=[0.38, 0.48],
                                         bbox=[0.10, 0.12, 0.80, 0.72])
        sources_table.auto_set_font_size(False)
        sources_table.set_fontsize(10)
        sources_table.scale(1, 1.4)
        for j in range(len(sources_data[0])):
            sources_table[(0, j)].set_facecolor('#6b7280')
            sources_table[(0, j)].set_text_props(color='white', fontweight='bold')
        
        pdf.savefig(fig1, bbox_inches='tight')
        plt.close(fig1)
        
        # ===== PAGE 2: Both Plots =====
        fig2 = plt.figure(figsize=(8.5, 11))
        gs2 = fig2.add_gridspec(2, 1, height_ratios=[1, 1], 
                                hspace=0.3, left=0.1, right=0.9, top=0.92, bottom=0.08)
        
        # --- Plot 1: Forecast vs Actual ---
        ax_plot1 = fig2.add_subplot(gs2[0])
        if forecasts is not None and len(forecasts) > 0:
            df_plot = forecasts.tail(168).copy()
            ax_plot1.plot(df_plot["timestamp"], df_plot["actual"], 
                         label="Actual", color='black', linewidth=1.5, alpha=0.8)
            ax_plot1.plot(df_plot["timestamp"], df_plot["lgbm"], 
                         label="LightGBM", color='#2563eb', linewidth=1.2, alpha=0.8)
            ax_plot1.fill_between(df_plot["timestamp"], df_plot["actual"], df_plot["lgbm"],
                                 alpha=0.2, color='#2563eb')
            ax_plot1.set_ylabel("Price (EUR/MWh)", fontsize=10)
            ax_plot1.set_title("Forecast vs Actual (Last 7 Days)", fontsize=12, fontweight='bold')
            ax_plot1.legend(loc='upper right', fontsize=9)
            ax_plot1.grid(True, alpha=0.3)
            ax_plot1.tick_params(axis='x', rotation=20, labelsize=8)
        else:
            ax_plot1.text(0.5, 0.5, "Forecast data not available", ha='center', va='center')
            ax_plot1.axis('off')
        
        # --- Plot 2: Hourly Performance ---
        ax_plot2 = fig2.add_subplot(gs2[1])
        if hourly_metrics is not None and len(hourly_metrics) > 0:
            x = hourly_metrics["hour"]
            ax_plot2.plot(x, hourly_metrics["baseline_mae"], 
                         marker="o", label="Baseline", linewidth=2, color="orange")
            ax_plot2.plot(x, hourly_metrics["lgbm_mae"], 
                         marker="s", label="LightGBM", linewidth=2, color="#2563eb")
            ax_plot2.set_xlabel("Hour of Day", fontsize=10)
            ax_plot2.set_ylabel("MAE (EUR/MWh)", fontsize=10)
            ax_plot2.set_title("Forecast Performance by Hour", fontsize=12, fontweight='bold')
            ax_plot2.set_xticks(range(0, 24, 2))
            ax_plot2.legend(loc='upper right', fontsize=9)
            ax_plot2.grid(True, alpha=0.3)
        else:
            ax_plot2.text(0.5, 0.5, "Hourly metrics not available", ha='center', va='center')
            ax_plot2.axis('off')
        
        pdf.savefig(fig2, bbox_inches='tight')
        plt.close(fig2)
    
    logger.info(f"Saved daily report to {pdf_path}")
    return pdf_path


def generate_submission_csv(as_of_date: datetime = None) -> Path:
    """
    Generate submission CSV with dated filename.
    
    Returns:
        Path to generated CSV
    """
    if as_of_date is None:
        as_of_date = datetime.now()
    
    date_str = as_of_date.strftime("%Y-%m-%d")
    
    forecast_path = SUPPORTING_DIR / "forecast_results.csv"
    if not forecast_path.exists():
        logger.error("Forecast results not found")
        return None
    
    results = pd.read_csv(forecast_path)
    results["timestamp"] = pd.to_datetime(results["timestamp"])
    
    submission = pd.DataFrame({
        "id": results["timestamp"].dt.strftime("%Y-%m-%d_%H"),
        "y_pred": results["lgbm"],
    })
    
    submission_path = OUTPUTS_DIR / f"submission_{date_str}.csv"
    submission.to_csv(submission_path, index=False)
    
    logger.info(f"Saved submission to {submission_path}")
    return submission_path


def generate_all_deliverables(as_of_date: datetime = None) -> dict:
    """
    Generate all final deliverables (PDF report + submission CSV).
    
    Returns:
        Dict with paths to generated files
    """
    if as_of_date is None:
        as_of_date = datetime.now()
    
    logger.info("=" * 60)
    logger.info("Generating final deliverables")
    logger.info("=" * 60)
    
    pdf_path = generate_pdf_report(as_of_date)
    csv_path = generate_submission_csv(as_of_date)
    
    return {
        "pdf_report": pdf_path,
        "submission_csv": csv_path,
    }


if __name__ == "__main__":
    generate_all_deliverables()


