"""
LLM-driven market commentary generation.

Uses OpenAI GPT to generate daily market drivers commentary
from computed metrics (no raw data, no hallucinated numbers).

This demonstrates AI/LLM as a productivity lever:
- Automates routine commentary writing
- Grounded in actual computed metrics
- Auditable (prompts and outputs logged)
"""
import logging
import os
from pathlib import Path
from datetime import datetime
from typing import Optional

import pandas as pd
from openai import OpenAI

from src.config import OPENAI_API_KEY, OUTPUTS_DIR, SUPPORTING_DIR, LOGS_DIR

LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "commentary.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def check_api_key() -> bool:
    """Check if OpenAI API key is configured."""
    if not OPENAI_API_KEY or OPENAI_API_KEY == "":
        logger.warning("OpenAI API key not configured")
        return False
    return True


def load_metrics() -> dict:
    """
    Load computed metrics from outputs.
    
    Returns:
        Dict with all metrics needed for commentary
    """
    logger.info("Loading metrics for commentary")
    
    metrics = {}
    
    # model performance
    model_metrics = pd.read_csv(OUTPUTS_DIR / "model_metrics.csv")
    # storing both list form (for logging/debug) and a keyed form (for safe lookup)
    records = model_metrics.to_dict("records")
    metrics["model_performance"] = records
    metrics["model_performance_by_model"] = {
        str(r.get("model")): r for r in records if pd.notna(r.get("model"))
    }
    
    forecast_results = pd.read_csv(SUPPORTING_DIR / "forecast_results.csv")
    forecast_results["timestamp"] = pd.to_datetime(forecast_results["timestamp"])
    recent = forecast_results.tail(168)  # Last 7 days
    
    metrics["recent_prices"] = {
        "actual_mean": recent["actual"].mean(),
        "actual_min": recent["actual"].min(),
        "actual_max": recent["actual"].max(),
        "forecast_mean": recent["lgbm"].mean(),
        "forecast_mae": (recent["actual"] - recent["lgbm"]).abs().mean(),
    }
    
    hourly_metrics = pd.read_csv(SUPPORTING_DIR / "hourly_metrics.csv")
    metrics["hourly_performance"] = {
        "best_hours": hourly_metrics.nsmallest(3, "lgbm_mae")["hour"].tolist(),
        "worst_hours": hourly_metrics.nlargest(3, "lgbm_mae")["hour"].tolist(),
    }
    
    curve_path = OUTPUTS_DIR / "curve_fair_values.csv"
    if curve_path.exists():
        try:
            curve_fv = pd.read_csv(curve_path)
            if len(curve_fv) > 0:
                metrics["curve_fair_values"] = curve_fv.to_dict("records")
            else:
                metrics["curve_fair_values"] = None
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            logger.warning("Curve fair values file is empty or invalid")
            metrics["curve_fair_values"] = None
    else:
        metrics["curve_fair_values"] = None
    
    return metrics


def build_commentary_prompt(metrics: dict) -> str:
    """
    Build prompt for LLM commentary generation.
    
    Focused on trader-relevant info only: signal, drivers, invalidation.
    
    Args:
        metrics: Dict of computed metrics
        
    Returns:
        Prompt string
    """
    # Get curve fair values if available
    curve_fv = metrics.get("curve_fair_values", [])
    week_fv = None
    month_fv = None
    shape_fv = None
    
    if curve_fv:
        for row in curve_fv:
            if row.get("period") == "next_week":
                week_fv = row.get("fv_lgbm")
            elif row.get("period") == "next_month":
                month_fv = row.get("fv_lgbm")
            elif row.get("period") == "next_week_peak":
                shape_fv = row.get("fv_shape")
    
    # Recent prices
    recent = metrics.get("recent_prices", {})
    avg_price = recent.get("actual_mean", 0)
    price_range = f"{recent.get('actual_min', 0):.0f}-{recent.get('actual_max', 0):.0f}"
    
    # Build fair value section
    fv_lines = []
    if week_fv:
        fv_lines.append(f"- Next week baseload: €{week_fv:.1f}/MWh")
    if month_fv:
        fv_lines.append(f"- Next month baseload: €{month_fv:.1f}/MWh")
    if shape_fv:
        shape_status = "elevated" if shape_fv > 5 else ("compressed" if shape_fv < 2 else "normal")
        fv_lines.append(f"- Peak shape: €{shape_fv:.1f}/MWh ({shape_status})")
    
    fv_section = "\n".join(fv_lines) if fv_lines else "Not available"

    prompt = f"""You are a power trading analyst. Write a BRIEF trading note (4-5 lines max).

            === MARKET DATA ===
            Recent price average: €{avg_price:.0f}/MWh (range: €{price_range})

            FAIR VALUES:
            {fv_section}

            === INSTRUCTIONS ===
            Write 4-5 lines ONLY covering:
            1. Current signal direction (bullish/bearish/neutral) based on fair values vs recent prices
            2. Key driver of the signal (shape, baseload level, or price trend)
            3. What would invalidate this view (e.g., wind surge, demand drop, outage)

            Rules:
            - NO model performance discussion
            - NO MAE/RMSE/accuracy metrics
            - NO technical jargon about forecasting
            - ONLY trading-relevant insight
            - Keep it actionable and brief

            Trading Note:"""
    
    return prompt


def generate_commentary_with_llm(prompt: str) -> Optional[str]:
    """
    Call OpenAI API to generate commentary.
    
    Args:
        prompt: The prompt to send
        
    Returns:
        Generated commentary string, or None if failed
    """
    if not check_api_key():
        logger.error("Cannot generate commentary: OpenAI API key not configured")
        return None
    
    try:
        logger.info("Calling OpenAI API for commentary generation")
        
        client = OpenAI(api_key=OPENAI_API_KEY)
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a power trading analyst."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            max_tokens=200,
        )
        
        commentary = response.choices[0].message.content.strip()
        
        logger.info("Commentary generated successfully")
        return commentary
        
    except Exception as e:
        logger.error(f"Failed to generate commentary: {e}")
        return None


def generate_fallback_commentary(metrics: dict) -> str:
    """
    Generate simple template-based commentary if LLM unavailable.
    
    Focused on trader-relevant info only.
    
    Args:
        metrics: Dict of computed metrics
        
    Returns:
        Template commentary string
    """
    logger.info("Generating fallback template commentary")
    
    avg_price = metrics['recent_prices']['actual_mean']
    min_price = metrics['recent_prices']['actual_min']
    max_price = metrics['recent_prices']['actual_max']
    
    # getting curve fair values
    curve_fv = metrics.get("curve_fair_values", [])
    week_fv = None
    shape_fv = None
    
    if curve_fv:
        for row in curve_fv:
            if row.get("period") == "next_week":
                week_fv = row.get("fv_lgbm")
            elif row.get("period") == "next_week_peak":
                shape_fv = row.get("fv_shape")
    
    # determining signal
    signal = "neutral"
    if week_fv and avg_price:
        if week_fv > avg_price + 5:
            signal = "bullish"
        elif week_fv < avg_price - 5:
            signal = "bearish"
    
    shape_status = ""
    if shape_fv:
        if shape_fv > 5:
            shape_status = "Peak shape elevated, supporting daytime prices."
        elif shape_fv < 2:
            shape_status = "Peak shape compressed, flat profile expected."
    
    week_fv_str = f"€{week_fv:.0f}/MWh" if week_fv else "N/A"
    
    commentary = f"""Signal: {signal.upper()} | Week FV: {week_fv_str} vs Recent Avg: €{avg_price:.0f}/MWh
{shape_status}
Price range last week: €{min_price:.0f}-{max_price:.0f}. Watch for wind forecast changes or unplanned outages to invalidate.
(Template - configure OPENAI_API_KEY for AI commentary)"""
    
    return commentary


def save_commentary(commentary: str, prompt: str) -> None:
    """
    Save commentary and prompt to files.
    
    Args:
        commentary: Generated commentary
        prompt: The prompt used
    """
    SUPPORTING_DIR.mkdir(parents=True, exist_ok=True)
    
    commentary_path = SUPPORTING_DIR / "market_commentary.txt"
    with open(commentary_path, "w", encoding="utf-8") as f:
        f.write(commentary)  # No header, just the commentary
    logger.info(f"Saved commentary to {commentary_path}")
    
    prompt_path = SUPPORTING_DIR / "commentary_prompt.txt"
    with open(prompt_path, "w", encoding="utf-8") as f:
        f.write(f"Generated: {datetime.now().isoformat()}\n")
        f.write("=" * 70 + "\n\n")
        f.write(prompt)
    logger.info(f"Saved prompt to {prompt_path}")


def run_commentary_generation() -> str:
    """
    Main entry point: load metrics, generate commentary, save.
    
    Returns:
        Generated commentary string
    """
    logger.info("=" * 60)
    logger.info("Starting commentary generation")
    logger.info("=" * 60)
    
    metrics = load_metrics()
    prompt = build_commentary_prompt(metrics)
    commentary = generate_commentary_with_llm(prompt)
    
    if commentary is None:
        logger.warning("LLM generation failed, using fallback template")
        commentary = generate_fallback_commentary(metrics)
    
    save_commentary(commentary, prompt)
    
    print("\n" + "=" * 70)
    print("MARKET COMMENTARY")
    print("=" * 70 + "\n")
    print(commentary)
    print("\n" + "=" * 70 + "\n")
    
    logger.info("=" * 60)
    logger.info("Commentary generation complete")
    logger.info("=" * 60)
    
    return commentary


if __name__ == "__main__":
    run_commentary_generation()

