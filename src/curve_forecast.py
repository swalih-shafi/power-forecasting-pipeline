"""
Forward (multi-day) price forecasting for prompt curve translation.

This module trains a simple model on:
- calendar features
- price-based lags/rolling stats that can be computed recursively from predicted prices
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.models import train_lgbm, train_ridge


def get_curve_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Feature columns for producing *forward* (multi-day) price paths used in curve translation.

    Constraint (information set):
    - We should be able to compute features for future timestamps without requiring
      future realized fundamentals (load/wind). Therefore we only allow:
      - calendar features
      - price-based lags/rolls that can be computed recursively from predicted prices
    """
    exclude_exact = {
        "price_eur_mwh",
    }

    exclude_prefixes = (
        "load_mw",
        "wind_onshore_mw",
        "wind_offshore_mw",
        "total_wind_mw",
        "residual_load_mw",
        "load_wind_ratio",
    )

    features: list[str] = []
    for c in df.columns:
        if c in exclude_exact:
            continue
        if any(c.startswith(p) for p in exclude_prefixes):
            continue
        features.append(c)

    numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    return numeric_features


def _ensure_calendar_features_for_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure calendar features exist for the dataframe index."""
    df = df.copy()
    if "hour" not in df.columns:
        df["hour"] = df.index.hour
    if "day_of_week" not in df.columns:
        df["day_of_week"] = df.index.dayofweek
    if "month" not in df.columns:
        df["month"] = df.index.month
    if "is_weekend" not in df.columns:
        df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
    return df


def _parse_lag_hours(col: str) -> Optional[int]:
    """
    Parse lag columns of the form: price_eur_mwh_lag_24h / price_eur_mwh_lag_168h.
    Returns lag hours as int or None.
    """
    if not col.startswith("price_eur_mwh_lag_"):
        return None
    suffix = col.replace("price_eur_mwh_lag_", "")
    if not suffix.endswith("h"):
        return None
    try:
        return int(suffix[:-1])
    except ValueError:
        return None


def _compute_price_features_at_timestamp(
    df_work: pd.DataFrame,
    ts: pd.Timestamp,
    feature_cols: list[str],
) -> None:
    """
    Compute price-based lag / rolling features for a single timestamp in df_work.

    Assumes df_work contains a `price_eur_mwh` column that has actuals for history
    and predictions filled as we step forward.
    """
    # lag features
    for col in feature_cols:
        lag_h = _parse_lag_hours(col)
        if lag_h is None:
            continue
        ref_ts = ts - pd.Timedelta(hours=lag_h)
        if ref_ts in df_work.index:
            df_work.loc[ts, col] = df_work.loc[ref_ts, "price_eur_mwh"]

    roll_col = "price_eur_mwh_rolling_mean_7d"
    if roll_col in feature_cols:
        end_ts = ts - pd.Timedelta(hours=24)
        start_ts = end_ts - pd.Timedelta(hours=167)
        if start_ts in df_work.index and end_ts in df_work.index:
            window = df_work.loc[start_ts:end_ts, "price_eur_mwh"]
            if window.notna().sum() > 0:
                df_work.loc[ts, roll_col] = window.mean()


def forecast_forward_prices_for_curve(
    df_features: pd.DataFrame,
    horizon_days: int = 40,
    model_type: str = "lgbm",
) -> pd.DataFrame:
    """
    Produce an ex-ante forward hourly forecast path for curve translation.

    Why this exists:
    - The next-day model can use lagged fundamentals, but multi-day forward horizons
      would require future realized load/wind (not available). For curve translation
      we therefore train a restricted model using only price-based + calendar features.

    Forecast timestamp convention:
    - We assume the forecast is run "as of" the last available timestamp in df_features,
      and produces a forward path for the next `horizon_days`.
    """
    df = df_features.sort_index().copy()
    if df.index.tz is None:
        df.index = pd.to_datetime(df.index, utc=True)

    feature_cols = get_curve_feature_columns(df)
    if len(feature_cols) == 0:
        raise ValueError("No curve feature columns available for forward forecasting")

    df = _ensure_calendar_features_for_index(df)

    train = df.dropna(subset=["price_eur_mwh"] + feature_cols)
    if len(train) < 24 * 30:
        raise ValueError(f"Insufficient training rows for forward curve forecast: {len(train)}")

    X_train = train[feature_cols]
    y_train = train["price_eur_mwh"]

    if model_type == "lgbm":
        model = train_lgbm(X_train, y_train)
    elif model_type == "ridge":
        model = train_ridge(X_train, y_train, alpha=1.0)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    last_ts = df.index.max()
    future_start = last_ts + pd.Timedelta(hours=1)
    future_end = last_ts + pd.Timedelta(days=horizon_days)
    future_index = pd.date_range(start=future_start, end=future_end, freq="h", tz=df.index.tz)

    df_work = df.copy()
    future_block = pd.DataFrame(index=future_index)
    df_work = pd.concat([df_work, future_block], axis=0)

    for c in feature_cols:
        if c not in df_work.columns:
            df_work[c] = np.nan
    if "price_eur_mwh" not in df_work.columns:
        df_work["price_eur_mwh"] = np.nan

    df_work = _ensure_calendar_features_for_index(df_work)

    preds: list[dict] = []

    for ts in future_index:
        _compute_price_features_at_timestamp(df_work, ts, feature_cols)

        row = df_work.loc[[ts], feature_cols]

        ref_baseline = ts - pd.Timedelta(hours=168)
        if ref_baseline in df_work.index and pd.notna(df_work.loc[ref_baseline, "price_eur_mwh"]):
            baseline = float(df_work.loc[ref_baseline, "price_eur_mwh"])
        else:
            baseline = float(df_work.loc[:ts, "price_eur_mwh"].ffill().iloc[-1]) if ts in df_work.index else np.nan

        if row.isna().any(axis=1).iloc[0]:
            ref = ts - pd.Timedelta(hours=168)
            if ref in df_work.index and pd.notna(df_work.loc[ref, "price_eur_mwh"]):
                y_hat = float(df_work.loc[ref, "price_eur_mwh"])
            else:
                y_hat = float(df_work.loc[:ts, "price_eur_mwh"].ffill().iloc[-1])
        else:
            y_hat = float(model.predict(row)[0])

        df_work.loc[ts, "price_eur_mwh"] = y_hat
        preds.append(
            {
                "timestamp": ts,
                "y_pred": y_hat,
                "baseline": baseline,
                "model": model_type,
            }
        )

    return pd.DataFrame(preds)


