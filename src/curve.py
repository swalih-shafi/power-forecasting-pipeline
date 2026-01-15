"""
Day-Ahead to Curve Translation.

Aggregates hourly DA forecasts into:
- Next-week baseload fair value
- Next-month baseload fair value
- Trading signal and invalidation logic
"""
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import numpy as np

from src.config import (
    OUTPUTS_DIR,
    SUPPORTING_DIR,
    LOGS_DIR,
    FEATURE_FILES,
    PEAK_HOURS,
    TRADING_EDGE_THRESHOLD,
    INVALIDATION_DEVIATION,
    INVALIDATION_CONSECUTIVE_DAYS,
)
from src.curve_forecast import forecast_forward_prices_for_curve

LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "curve.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def load_forecast_results() -> pd.DataFrame:
    """Load forecast results from supporting folder."""
    logger.info("Loading forecast results")
    results_path = SUPPORTING_DIR / "forecast_results.csv"
    df = pd.read_csv(results_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def load_or_generate_forward_forecast(horizon_days: int = 40) -> pd.DataFrame:
    """
    Load (or generate) an ex-ante forward hourly forecast path used for curve translation.

    This avoids a common information-set pitfall: you cannot build next-week/next-month
    views from a 24h-ahead backtest output unless you actually generate multi-day
    forecasts as-of a single timestamp.
    """
    fwd_path = SUPPORTING_DIR / "forward_hourly_forecast.csv"
    if fwd_path.exists():
        logger.info(f"Loading forward forecast from {fwd_path}")
        fwd = pd.read_csv(fwd_path)
        fwd["timestamp"] = pd.to_datetime(fwd["timestamp"])
        return fwd

    logger.info("Generating forward hourly forecast for curve translation")
    df_features = pd.read_parquet(FEATURE_FILES["features"]).sort_index()
    fwd = forecast_forward_prices_for_curve(df_features, horizon_days=horizon_days, model_type="lgbm")

    SUPPORTING_DIR.mkdir(parents=True, exist_ok=True)
    fwd.to_csv(fwd_path, index=False)
    logger.info(f"Saved forward forecast to {fwd_path}")
    return fwd


def aggregate_to_baseload(df: pd.DataFrame, price_col: str = "lgbm") -> float:
    """
    Calculate baseload average (all 24 hours).
    
    Args:
        df: DataFrame with hourly prices
        price_col: Column to aggregate (lgbm, actual, baseline)
        
    Returns:
        Baseload average price
    """
    return df[price_col].mean()


def calculate_weekly_fair_value(
    results: pd.DataFrame,
    as_of_date: pd.Timestamp = None,
) -> dict:
    """
    Calculate next-week baseload fair value.
    
    "Next week" = upcoming Mon-Sun delivery week.
    
    Args:
        results: Forecast results DataFrame
        as_of_date: Date to calculate from (default: last date in results)
        
    Returns:
        Dict with fair value calculation
    """
    if as_of_date is None:
        as_of_date = results["timestamp"].min() - pd.Timedelta(hours=1)
    
    if as_of_date.tz is None:
        as_of_date = pd.Timestamp(as_of_date, tz="UTC")
    
    # find next Monday
    days_ahead = (7 - as_of_date.weekday()) % 7
    if days_ahead == 0:
        days_ahead = 7
    next_monday = as_of_date + timedelta(days=days_ahead)
    next_monday = next_monday.normalize()
    
    week_start = next_monday
    week_end = next_monday + timedelta(days=7)
    week_mask = (results["timestamp"] >= week_start) & (results["timestamp"] < week_end)
    week_data = results[week_mask]
    
    if len(week_data) == 0:
        logger.warning(f"No forecast data for week starting {week_start.date()}")
        return None
    
    # calculate baseload fair value
    fv_lgbm = aggregate_to_baseload(week_data, "lgbm")
    fv_baseline = (
        aggregate_to_baseload(week_data, "baseline")
        if "baseline" in week_data.columns
        else np.nan
    )
    
    # if we have actuals, calculate realized
    if "actual" in week_data.columns and week_data["actual"].notna().any():
        fv_actual = aggregate_to_baseload(week_data[week_data["actual"].notna()], "actual")
    else:
        fv_actual = None
    
    return {
        "period": "next_week",
        "start_date": week_start,
        "end_date": week_end,
        "hours": len(week_data),
        "fv_lgbm": fv_lgbm,
        "fv_baseline": fv_baseline,
        "fv_actual": fv_actual,
    }


def calculate_monthly_fair_value(
    results: pd.DataFrame,
    as_of_date: pd.Timestamp = None,
) -> dict:
    """
    Calculate next-month baseload fair value.
    
    "Next month" = upcoming calendar month.
    
    Args:
        results: Forecast results DataFrame
        as_of_date: Date to calculate from (default: last date in results)
        
    Returns:
        Dict with fair value calculation
    """
    if as_of_date is None:
        as_of_date = results["timestamp"].min() - pd.Timedelta(hours=1)
    
    if as_of_date.tz is None:
        as_of_date = pd.Timestamp(as_of_date, tz="UTC")
    
    # next month
    if as_of_date.month == 12:
        next_month_start = pd.Timestamp(datetime(as_of_date.year + 1, 1, 1), tz="UTC")
    else:
        next_month_start = pd.Timestamp(datetime(as_of_date.year, as_of_date.month + 1, 1), tz="UTC")
    
    if next_month_start.month == 12:
        month_end = pd.Timestamp(datetime(next_month_start.year + 1, 1, 1), tz="UTC")
    else:
        month_end = pd.Timestamp(datetime(next_month_start.year, next_month_start.month + 1, 1), tz="UTC")
    
    month_mask = (results["timestamp"] >= next_month_start) & (results["timestamp"] < month_end)
    month_data = results[month_mask]
    
    if len(month_data) == 0:
        logger.warning(f"No forecast data for month starting {next_month_start.date()}")
        return None
    
    fv_lgbm = aggregate_to_baseload(month_data, "lgbm")
    fv_baseline = (
        aggregate_to_baseload(month_data, "baseline")
        if "baseline" in month_data.columns
        else np.nan
    )
    
    if "actual" in month_data.columns and month_data["actual"].notna().any():
        fv_actual = aggregate_to_baseload(month_data[month_data["actual"].notna()], "actual")
    else:
        fv_actual = None
    
    return {
        "period": "next_month",
        "start_date": next_month_start,
        "end_date": month_end,
        "hours": len(month_data),
        "fv_lgbm": fv_lgbm,
        "fv_baseline": fv_baseline,
        "fv_actual": fv_actual,
    }


def calculate_prompt_window_fair_value(
    results: pd.DataFrame,
    window_days: int,
    as_of_date: pd.Timestamp = None,
) -> Optional[dict]:
    """
    Fallback fair value: prompt N-day baseload strip starting immediately after as_of_date.

    This is robust when calendar "next week/month" is not fully covered by the available
    forward horizon (e.g., short forward run near month-end).
    """
    if as_of_date is None:
        as_of_date = results["timestamp"].min() - pd.Timedelta(hours=1)

    if as_of_date.tz is None:
        as_of_date = pd.Timestamp(as_of_date, tz="UTC")

    start = as_of_date
    end = as_of_date + timedelta(days=window_days)

    mask = (results["timestamp"] >= start) & (results["timestamp"] < end)
    data = results[mask]
    if len(data) == 0:
        return None

    fv_lgbm = aggregate_to_baseload(data, "lgbm")
    fv_baseline = aggregate_to_baseload(data, "baseline") if "baseline" in data.columns else np.nan

    return {
        "period": f"prompt_{window_days}d",
        "start_date": start,
        "end_date": end,
        "hours": len(data),
        "fv_lgbm": fv_lgbm,
        "fv_baseline": fv_baseline,
        "fv_actual": None,
    }


def calculate_peak_fair_value(
    results: pd.DataFrame,
    as_of_date: pd.Timestamp = None,
) -> Optional[dict]:
    """
    Calculate next-week peak fair value.
    
    Peak hours: 8-19 on weekdays (German market standard).
    
    Args:
        results: Forecast results DataFrame
        as_of_date: Date to calculate from
        
    Returns:
        Dict with peak fair value and shape
    """
    if as_of_date is None:
        as_of_date = results["timestamp"].min() - pd.Timedelta(hours=1)
    
    if as_of_date.tz is None:
        as_of_date = pd.Timestamp(as_of_date, tz="UTC")
    
    days_ahead = (7 - as_of_date.weekday()) % 7
    if days_ahead == 0:
        days_ahead = 7
    next_monday = as_of_date + timedelta(days=days_ahead)
    next_monday = next_monday.normalize()
    
    week_start = next_monday
    week_end = next_monday + timedelta(days=7)
    
    week_mask = (results["timestamp"] >= week_start) & (results["timestamp"] < week_end)
    week_data = results[week_mask].copy()
    
    if len(week_data) == 0:
        return None
    
    week_data["hour"] = week_data["timestamp"].dt.hour
    week_data["is_weekday"] = week_data["timestamp"].dt.dayofweek < 5
    
    # peak mask: hours 8-19 on weekdays
    peak_mask = week_data["hour"].isin(PEAK_HOURS) & week_data["is_weekday"]
    peak_data = week_data[peak_mask]
    
    if len(peak_data) == 0:
        return None
    
    fv_peak = peak_data["lgbm"].mean()
    fv_baseload = week_data["lgbm"].mean()
    fv_shape = fv_peak - fv_baseload
    
    if "baseline" in peak_data.columns and peak_data["baseline"].notna().any():
        baseline_peak = peak_data["baseline"].mean()
        baseline_baseload = week_data["baseline"].mean()
        baseline_shape = baseline_peak - baseline_baseload
    else:
        baseline_peak = np.nan
        baseline_shape = np.nan
    
    return {
        "period": "next_week_peak",
        "start_date": week_start,
        "end_date": week_end,
        "peak_hours": len(peak_data),
        "fv_peak": fv_peak,
        "fv_baseload": fv_baseload,
        "fv_shape": fv_shape,
        "baseline_shape": baseline_shape,
    }


def generate_trading_signal(
    fv: dict,
    market_price: float = None,
    confidence_threshold: float = None,
) -> dict:
    """
    Generate trading signal from fair value.
    
    Signal logic:
    - If FV > market_price + threshold: BUY (market cheap)
    - If FV < market_price - threshold: SELL (market rich)
    - Otherwise: NEUTRAL
    
    Args:
        fv: Fair value dict from calculate_*_fair_value
        market_price: Current market price for the period (if available)
        confidence_threshold: Minimum edge required to trade (EUR/MWh).
                              Defaults to TRADING_EDGE_THRESHOLD from config.
        
    Returns:
        Dict with signal and reasoning
    """
    if confidence_threshold is None:
        confidence_threshold = TRADING_EDGE_THRESHOLD
        
    fv_price = fv["fv_lgbm"]
    
    if market_price is None:
        signal = "NO_MARKET_PRICE"
        edge = None
        reasoning = "No market price available for comparison"
    else:
        edge = fv_price - market_price
        
        if edge > confidence_threshold:
            signal = "BUY"
            reasoning = f"FV ({fv_price:.2f}) > Market ({market_price:.2f}) by {edge:.2f} EUR/MWh"
        elif edge < -confidence_threshold:
            signal = "SELL"
            reasoning = f"FV ({fv_price:.2f}) < Market ({market_price:.2f}) by {abs(edge):.2f} EUR/MWh"
        else:
            signal = "NEUTRAL"
            reasoning = f"Edge ({edge:.2f} EUR/MWh) below threshold ({confidence_threshold} EUR/MWh)"
    
    return {
        "signal": signal,
        "fv_price": fv_price,
        "market_price": market_price,
        "edge": edge,
        "reasoning": reasoning,
    }


def check_invalidation_status() -> dict:
    """
    Check if the signal should be invalidated based on recent forecast performance.
    
    Computes whether realized DA prices have deviated from forecasts by more than
    the configured threshold for the configured number of consecutive days.
    
    Returns:
        Dict with invalidation status and details
    """
    from src.config import SUPPORTING_DIR
    
    forecast_path = SUPPORTING_DIR / "forecast_results.csv"
    if not forecast_path.exists():
        return {
            "is_valid": True,
            "status": "VALID",
            "reason": "No forecast history available for validation",
            "consecutive_breaches": 0,
            "recent_daily_errors": [],
        }
    
    try:
        df = pd.read_csv(forecast_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["date"] = df["timestamp"].dt.date
        
        # calculate daily mean absolute error
        daily_mae = df.groupby("date").apply(
            lambda x: (x["actual"] - x["lgbm"]).abs().mean()
        ).reset_index()
        daily_mae.columns = ["date", "daily_mae"]
        daily_mae = daily_mae.sort_values("date")
        
        check_days = min(len(daily_mae), INVALIDATION_CONSECUTIVE_DAYS + 2)
        recent = daily_mae.tail(check_days)
        
        recent_errors = recent["daily_mae"].tolist()
        recent_dates = [str(d) for d in recent["date"].tolist()]
        
        max_consecutive = 0
        current_streak = 0
        breach_dates = []
        
        for i, mae in enumerate(recent_errors):
            if mae > INVALIDATION_DEVIATION:
                current_streak += 1
                breach_dates.append(recent_dates[i])
                max_consecutive = max(max_consecutive, current_streak)
            else:
                current_streak = 0
        
        # determine validity
        is_valid = max_consecutive < INVALIDATION_CONSECUTIVE_DAYS
        
        if is_valid:
            status = "VALID"
            reason = f"No {INVALIDATION_CONSECUTIVE_DAYS}+ consecutive days with MAE > {INVALIDATION_DEVIATION:.0f} EUR/MWh"
        else:
            status = "INVALIDATED"
            reason = f"{max_consecutive} consecutive days with MAE > {INVALIDATION_DEVIATION:.0f} EUR/MWh"
        
        return {
            "is_valid": is_valid,
            "status": status,
            "reason": reason,
            "consecutive_breaches": max_consecutive,
            "recent_daily_errors": list(zip(recent_dates[-5:], [f"{e:.1f}" for e in recent_errors[-5:]])),
            "threshold": INVALIDATION_DEVIATION,
            "required_days": INVALIDATION_CONSECUTIVE_DAYS,
        }
        
    except Exception as e:
        logger.warning(f"Could not check invalidation status: {e}")
        return {
            "is_valid": True,
            "status": "VALID",
            "reason": f"Could not compute: {e}",
            "consecutive_breaches": 0,
            "recent_daily_errors": [],
        }


def define_invalidation_logic() -> str:
    """
    Define when the trading signal should be invalidated.
    
    Uses thresholds from config.py for consistency.
    
    Returns:
        String describing invalidation conditions
    """
    return f"""
SIGNAL INVALIDATION CONDITIONS:

The fair value signal should be invalidated if:

1. **Fundamental Shift** (supply/demand)
   - Unexpected outage: nuclear plant offline, major wind farm down
   - Weather shock: extreme cold/heat wave changing load profile
   - Interconnector failure: loss of import/export capacity

2. **Model Breakdown** (forecast quality)
   - Realized DA prices deviate > {INVALIDATION_DEVIATION:.0f} EUR/MWh from forecast for {INVALIDATION_CONSECUTIVE_DAYS}+ consecutive days
   - Fundamental drivers (load, wind) outside historical range
   - Market structure change (new capacity, policy change)

3. **Market Regime Change**
   - Fuel price shock (gas, coal, carbon)
   - Regulatory intervention (price caps, market suspension)
   - Liquidity dry-up (bid-ask spreads widen significantly)

4. **Time Decay**
   - Signal older than 24 hours (reforecast daily)
   - Approaching delivery (within 48h, switch to intraday)

RECOMMENDED ACTIONS:
- Monitor realized vs forecast daily
- Set stop-loss at 2x expected MAE
- Reforecast after any invalidation trigger
- Trade only if edge > {TRADING_EDGE_THRESHOLD:.0f} EUR/MWh (configured threshold)
"""


def run_curve_translation() -> dict:
    """
    Main entry point: calculate fair values and generate signals.
    
    Returns:
        Dict with curve translation results
    """
    logger.info("=" * 60)
    logger.info("Starting curve translation")
    logger.info("=" * 60)
    
    fwd = load_or_generate_forward_forecast(horizon_days=40)
    
    fwd_for_curve = fwd.rename(columns={"y_pred": "lgbm"}).copy()
    if "baseline" not in fwd_for_curve.columns:
        fwd_for_curve["baseline"] = np.nan
    weekly_fv = calculate_weekly_fair_value(fwd_for_curve)
    monthly_fv = calculate_monthly_fair_value(fwd_for_curve)

    if weekly_fv is None:
        weekly_fv = calculate_prompt_window_fair_value(fwd_for_curve, window_days=7)
    if monthly_fv is None:
        monthly_fv = calculate_prompt_window_fair_value(fwd_for_curve, window_days=30)
    
    peak_fv = calculate_peak_fair_value(fwd_for_curve)
    
    # no market prices available, so demonstrate logic
    if weekly_fv:
        weekly_signal = generate_trading_signal(weekly_fv, market_price=None)
    else:
        weekly_signal = None
    
    if monthly_fv:
        monthly_signal = generate_trading_signal(monthly_fv, market_price=None)
    else:
        monthly_signal = None
    
    invalidation = define_invalidation_logic()
    invalidation_status = check_invalidation_status()
    
    curve_results = {
        "weekly_fv": weekly_fv,
        "monthly_fv": monthly_fv,
        "peak_fv": peak_fv,
        "weekly_signal": weekly_signal,
        "monthly_signal": monthly_signal,
        "invalidation_logic": invalidation,
        "invalidation_status": invalidation_status,
    }
    
    print_curve_summary(curve_results)
    
    save_curve_results(curve_results)
    
    logger.info("=" * 60)
    logger.info("Curve translation complete")
    logger.info("=" * 60)
    
    return curve_results


def print_curve_summary(results: dict) -> None:
    """Print human-readable curve translation summary."""
    print("\n" + "=" * 70)
    print("CURVE TRANSLATION SUMMARY")
    print("=" * 70)
    
    # Weekly
    if results["weekly_fv"]:
        wfv = results["weekly_fv"]
        print(f"\n📅 NEXT WEEK BASELOAD")
        print(f"   Delivery: {wfv['start_date'].date()} to {wfv['end_date'].date()}")
        print(f"   Fair Value (LightGBM): {wfv['fv_lgbm']:.2f} EUR/MWh")
        print(f"   Fair Value (Baseline): {wfv['fv_baseline']:.2f} EUR/MWh")
        print(f"   Hours covered: {wfv['hours']}")
    
    # Monthly
    if results["monthly_fv"]:
        mfv = results["monthly_fv"]
        print(f"\n📅 NEXT MONTH BASELOAD")
        print(f"   Delivery: {mfv['start_date'].date()} to {mfv['end_date'].date()}")
        print(f"   Fair Value (LightGBM): {mfv['fv_lgbm']:.2f} EUR/MWh")
        print(f"   Fair Value (Baseline): {mfv['fv_baseline']:.2f} EUR/MWh")
        print(f"   Hours covered: {mfv['hours']}")
    
    # Peak Shape
    if results.get("peak_fv"):
        pfv = results["peak_fv"]
        print(f"\n📊 NEXT WEEK PEAK SHAPE")
        print(f"   Peak Fair Value: {pfv['fv_peak']:.2f} EUR/MWh")
        print(f"   Baseload Fair Value: {pfv['fv_baseload']:.2f} EUR/MWh")
        print(f"   Shape (Peak - BL): {pfv['fv_shape']:.2f} EUR/MWh")
        print(f"   Peak hours covered: {pfv['peak_hours']}")
    
    print("\n" + "-" * 70)
    print("TRADING DESK USAGE")
    print("-" * 70)
    print(f"""
How to use these fair values:

1. **Compare to market prices**
   - Check prompt week/month forward prices on EEX
   - Calculate edge: FV - Market Price
   - Trade if edge > {TRADING_EDGE_THRESHOLD:.0f} EUR/MWh (configured threshold)

2. **Position sizing**
   - Base size on forecast confidence (use RMSE as uncertainty)
   - Reduce size if forecast MAE has been elevated recently
   - Scale with liquidity (prompt week more liquid than month)

3. **Execution**
   - Week: Trade on EEX German Power Week futures
   - Month: Trade on EEX German Power Month futures
   - Or express via shape: buy/sell DA vs forward spread

4. **Risk management**
   - See invalidation logic below
   - Monitor realized vs forecast daily
   - Reforecast after fundamental changes
""")
    
    print("\n" + "=" * 70 + "\n")


def save_curve_results(results: dict) -> None:
    """Save curve translation results to file."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    
    fv_data = []
    
    if results["weekly_fv"]:
        wfv = results["weekly_fv"]
        fv_data.append({
            "period": "next_week",
            "start_date": wfv["start_date"],
            "end_date": wfv["end_date"],
            "hours": wfv["hours"],
            "fv_lgbm": wfv["fv_lgbm"],
            "fv_baseline": wfv["fv_baseline"],
        })
    
    if results["monthly_fv"]:
        mfv = results["monthly_fv"]
        fv_data.append({
            "period": "next_month",
            "start_date": mfv["start_date"],
            "end_date": mfv["end_date"],
            "hours": mfv["hours"],
            "fv_lgbm": mfv["fv_lgbm"],
            "fv_baseline": mfv["fv_baseline"],
        })
    
    if results.get("peak_fv"):
        pfv = results["peak_fv"]
        fv_data.append({
            "period": "next_week_peak",
            "start_date": pfv["start_date"],
            "end_date": pfv["end_date"],
            "hours": pfv["peak_hours"],
            "fv_lgbm": pfv["fv_peak"],
            "fv_baseline": np.nan,
            "fv_shape": pfv["fv_shape"],
        })
    
    fv_df = pd.DataFrame(fv_data)
    fv_path = OUTPUTS_DIR / "curve_fair_values.csv"
    fv_df.to_csv(fv_path, index=False)
    logger.info(f"Saved fair values to {fv_path}")
    
    SUPPORTING_DIR.mkdir(parents=True, exist_ok=True)
    invalidation_path = SUPPORTING_DIR / "invalidation_logic.txt"
    with open(invalidation_path, "w") as f:
        f.write(results["invalidation_logic"])
    logger.info(f"Saved invalidation logic to {invalidation_path}")
    
    if results.get("invalidation_status"):
        status = results["invalidation_status"]
        status_df = pd.DataFrame([{
            "status": status["status"],
            "is_valid": status["is_valid"],
            "reason": status["reason"],
            "consecutive_breaches": status["consecutive_breaches"],
            "threshold_eur_mwh": status.get("threshold", 50),
            "required_consecutive_days": status.get("required_days", 3),
        }])
        status_path = SUPPORTING_DIR / "invalidation_status.csv"
        status_df.to_csv(status_path, index=False)
        logger.info(f"Saved invalidation status to {status_path}")


if __name__ == "__main__":
    run_curve_translation()

