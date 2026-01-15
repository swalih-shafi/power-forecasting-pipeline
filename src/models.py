"""
Forecasting models with walk-forward validation.

Models:
- Baseline: Last-week-same-hour
- LightGBM: Tree-based with all features

Validation: Walk-forward (expanding window)
"""
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

from src.config import (
    FEATURE_FILES,
    OUTPUTS_DIR,
    SUPPORTING_DIR,
    LOGS_DIR,
    TEST_DAYS,
    MIN_TRAIN_DAYS,
)

LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "models.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# Model Configuration
LGBM_PARAMS = {
    "objective": "regression",
    "metric": "mae",
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
    "n_estimators": 300,
}

LEAKY_CURRENT_HOUR_FEATURES = {
    # current-hour realized fundamentals (not known ex-ante for next-day delivery)
    "load_mw",
    "wind_onshore_mw",
    "wind_offshore_mw",
    "total_wind_mw",
    "residual_load_mw",
    "load_wind_ratio",
}


def load_features() -> pd.DataFrame:
    """Load feature dataset."""
    logger.info(f"Loading features from {FEATURE_FILES['features']}")
    df = pd.read_parquet(FEATURE_FILES["features"])
    logger.info(f"Loaded {len(df)} rows with {len(df.columns)} features")
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Get list of feature columns (exclude target).
    
    Returns all columns except the target (price_eur_mwh) and any columns
    we shouldn't use for prediction.
    """
    exclude = {
        "price_eur_mwh",
        *LEAKY_CURRENT_HOUR_FEATURES,
    }
    
    features = [c for c in df.columns if c not in exclude]
    return features


def baseline_forecast(df: pd.DataFrame) -> pd.Series:
    """
    Baseline model: Last-week-same-hour (168h lag).
    
    Forecast = price from exactly 1 week ago at the same hour.
    """
    return df["price_eur_mwh_lag_168h"]


def train_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Optional[dict] = None,
) -> lgb.LGBMRegressor:
    """
    Train LightGBM model.
    
    Args:
        X_train: Training features
        y_train: Training target
        params: Model parameters (default: LGBM_PARAMS)
        
    Returns:
        Trained model
    """
    if params is None:
        params = LGBM_PARAMS
    
    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train)
    
    return model


def train_ridge(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    alpha: float = 1.0,
) -> Pipeline:
    """
    Train Ridge regression with feature scaling.

    Ridge provides a strong, simple benchmark between naive and tree models and
    tends to be more stable out-of-sample than unregularized linear regression.
    """
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha, random_state=42)),
        ]
    )
    model.fit(X_train, y_train)
    return model

def walk_forward_validation(
    df: pd.DataFrame,
    feature_cols: list[str],
    test_days: int = TEST_DAYS,
    min_train_days: int = MIN_TRAIN_DAYS,
) -> pd.DataFrame:
    """
    Perform walk-forward validation.
    
    Strategy:
    - Start with minimum training period (min_train_days)
    - For each test day:
        - Train on all data up to test day
        - Predict next 24 hours
        - Move forward 1 day
    
    Args:
        df: Feature dataset
        feature_cols: List of feature column names
        test_days: Number of days to use as test set
        min_train_days: Minimum training days required
        
    Returns:
        DataFrame with columns: timestamp, actual, baseline, ridge, lgbm, ensemble
    """
    logger.info("=" * 60)
    logger.info("Starting walk-forward validation")
    logger.info("=" * 60)
    
    df = df.sort_index()
    
    df_clean = df.dropna(subset=["price_eur_mwh"] + feature_cols)
    logger.info(f"Clean data: {len(df_clean)} rows (dropped {len(df) - len(df_clean)} NaN rows)")
    
    test_start = df_clean.index.max() - pd.Timedelta(days=test_days)
    
    train_df = df_clean[df_clean.index < test_start]
    test_df = df_clean[df_clean.index >= test_start]
    
    logger.info(f"Initial train: {len(train_df)} rows ({train_df.index.min()} to {train_df.index.max()})")
    logger.info(f"Test: {len(test_df)} rows ({test_df.index.min()} to {test_df.index.max()})")
    
    train_days = (train_df.index.max() - train_df.index.min()).days
    if train_days < min_train_days:
        raise ValueError(
            f"Insufficient training data: {train_days} days < {min_train_days} required"
        )
    
    results = []
    
    # Walk forward by day
    test_dates = test_df.index.normalize().unique()
    
    logger.info(f"Forecasting {len(test_dates)} days...")
    
    for i, test_date in enumerate(test_dates):
        # get data for this test day (24 hours)
        test_day_mask = (test_df.index >= test_date) & (test_df.index < test_date + pd.Timedelta(days=1))
        test_day = test_df[test_day_mask]
        
        if len(test_day) == 0:
            continue
        
        # get training data (everything before this day)
        train_mask = df_clean.index < test_date
        train_data = df_clean[train_mask]
        
        if len(train_data) < min_train_days * 24:
            logger.warning(f"Skipping {test_date.date()}: insufficient training data")
            continue
        
        X_train = train_data[feature_cols]
        y_train = train_data["price_eur_mwh"]
        
        X_test = test_day[feature_cols]
        y_test = test_day["price_eur_mwh"]
        
        baseline_pred = baseline_forecast(test_day)

        # Train Ridge
        ridge_model = train_ridge(X_train, y_train, alpha=1.0)
        ridge_pred = ridge_model.predict(X_test)
        
        # Train LightGBM
        lgbm_model = train_lgbm(X_train, y_train)
        lgbm_pred = lgbm_model.predict(X_test)

        # Simple ensemble (equal-weight) between Ridge and LightGBM.
        ensemble_pred = 0.5 * ridge_pred + 0.5 * lgbm_pred
        
        for idx, (actual, baseline, ridge_val, lgbm_val, ens_val) in enumerate(
            zip(y_test, baseline_pred, ridge_pred, lgbm_pred, ensemble_pred)
        ):
            results.append({
                "timestamp": y_test.index[idx],
                "actual": actual,
                "baseline": baseline,
                "ridge": ridge_val,
                "lgbm": lgbm_val,
                "ensemble": ens_val,
            })
        
        if (i + 1) % 5 == 0 or i == 0:
            logger.info(f"  Processed {i + 1}/{len(test_dates)} days")
    
    results_df = pd.DataFrame(results)
    results_df["timestamp"] = pd.to_datetime(results_df["timestamp"])
    
    logger.info(f"Generated {len(results_df)} forecasts")
    
    return results_df


def calculate_metrics(results: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate performance metrics for each model.
    
    Args:
        results: DataFrame with actual, baseline, lgbm columns
        
    Returns:
        DataFrame with metrics per model
    """
    logger.info("Calculating metrics")
    
    metrics = []
    
    for model_name in ["baseline", "ridge", "lgbm", "ensemble"]:
        actual = results["actual"]
        pred = results[model_name]
        
        mae = mean_absolute_error(actual, pred)
        rmse = np.sqrt(mean_squared_error(actual, pred))

        # filtered MAPE
        price_threshold = 10.0  # EUR/MWh
        valid_for_mape = actual > price_threshold
        if valid_for_mape.any():
            mape = np.mean(np.abs((actual[valid_for_mape] - pred[valid_for_mape]) / actual[valid_for_mape])) * 100
        else:
            mape = np.nan
        
        # Tail metric
        abs_errors = np.abs(actual - pred)
        p95_ae = np.percentile(abs_errors, 95)
        
        # Max absolute error
        max_ae = abs_errors.max()
        
        metrics.append({
            "model": model_name,
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
            "p95_ae": p95_ae,
            "max_ae": max_ae,
        })
        
        logger.info(f"  {model_name}: MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.2f}%, P95_AE={p95_ae:.2f}, Max_AE={max_ae:.2f}")
    
    return pd.DataFrame(metrics)


def calculate_hourly_metrics(results: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate metrics per hour of day.
    
    Shows which hours are easier/harder to forecast.
    """
    logger.info("Calculating hourly metrics")
    
    results = results.copy()
    results["hour"] = pd.to_datetime(results["timestamp"]).dt.hour
    
    hourly_metrics = []
    
    for hour in range(24):
        hour_data = results[results["hour"] == hour]
        
        if len(hour_data) == 0:
            continue
        
        actual = hour_data["actual"]
        baseline = hour_data["baseline"]
        ridge = hour_data["ridge"]
        lgbm = hour_data["lgbm"]
        ensemble = hour_data["ensemble"]
        
        hourly_metrics.append({
            "hour": hour,
            "baseline_mae": mean_absolute_error(actual, baseline),
            "ridge_mae": mean_absolute_error(actual, ridge),
            "lgbm_mae": mean_absolute_error(actual, lgbm),
            "ensemble_mae": mean_absolute_error(actual, ensemble),
            "baseline_rmse": np.sqrt(mean_squared_error(actual, baseline)),
            "ridge_rmse": np.sqrt(mean_squared_error(actual, ridge)),
            "lgbm_rmse": np.sqrt(mean_squared_error(actual, lgbm)),
            "ensemble_rmse": np.sqrt(mean_squared_error(actual, ensemble)),
        })
    
    return pd.DataFrame(hourly_metrics)


def save_results(
    results: pd.DataFrame,
    metrics: pd.DataFrame,
    hourly_metrics: pd.DataFrame,
) -> None:
    """Save forecasting results and metrics."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    SUPPORTING_DIR.mkdir(parents=True, exist_ok=True)
    
    # Forecast results
    results_path = SUPPORTING_DIR / "forecast_results.csv"
    results.to_csv(results_path, index=False)
    logger.info(f"Saved forecast results to {results_path}")
    
    # Overall metrics
    metrics_path = OUTPUTS_DIR / "model_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    logger.info(f"Saved metrics to {metrics_path}")
    
    # Hourly metrics
    hourly_path = SUPPORTING_DIR / "hourly_metrics.csv"
    hourly_metrics.to_csv(hourly_path, index=False)
    logger.info(f"Saved hourly metrics to {hourly_path}")


def print_forecast_summary(results: pd.DataFrame, metrics: pd.DataFrame) -> None:
    """Print human-readable forecast summary."""
    print("\n" + "=" * 70)
    print("FORECASTING SUMMARY")
    print("=" * 70)
    
    print(f"\nForecast period: {results['timestamp'].min()} to {results['timestamp'].max()}")
    print(f"Total forecasts: {len(results):,} hours")
    
    print("\nModel Performance:")
    print(metrics.to_string(index=False))
    
    # Improvement
    baseline_mae = metrics.loc[metrics["model"] == "baseline", "mae"].values[0]
    lgbm_mae = metrics.loc[metrics["model"] == "lgbm", "mae"].values[0]
    ridge_mae = metrics.loc[metrics["model"] == "ridge", "mae"].values[0]
    ens_mae = metrics.loc[metrics["model"] == "ensemble", "mae"].values[0]

    lgbm_improvement = (baseline_mae - lgbm_mae) / baseline_mae * 100
    ridge_improvement = (baseline_mae - ridge_mae) / baseline_mae * 100
    ens_improvement = (baseline_mae - ens_mae) / baseline_mae * 100
    
    print(f"\nRidge improvement over baseline: {ridge_improvement:.1f}%")
    print(f"LightGBM improvement over baseline: {lgbm_improvement:.1f}%")
    print(f"Ensemble improvement over baseline: {ens_improvement:.1f}%")

    delta = ens_mae - lgbm_mae
    print(f"\nRobustness check (Ensemble vs LightGBM): ΔMAE={delta:+.2f} EUR/MWh")
    
    lgbm_p95 = metrics.loc[metrics["model"] == "lgbm", "p95_ae"].values[0]
    lgbm_max = metrics.loc[metrics["model"] == "lgbm", "max_ae"].values[0]
    print(f"\nTail Risk (LightGBM): P95_AE={lgbm_p95:.2f} EUR/MWh, Max_AE={lgbm_max:.2f} EUR/MWh")
    
    print("\nSample forecasts (first 5 hours):")
    sample = results.head(5)[["timestamp", "actual", "baseline", "ridge", "lgbm", "ensemble"]].copy()
    sample["baseline_error"] = sample["actual"] - sample["baseline"]
    sample["ridge_error"] = sample["actual"] - sample["ridge"]
    sample["lgbm_error"] = sample["actual"] - sample["lgbm"]
    sample["ensemble_error"] = sample["actual"] - sample["ensemble"]
    print(sample.to_string(index=False))
    
    print("\n" + "=" * 70 + "\n")


def run_forecasting() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Main entry point: load features, train models, validate, save results.
    
    Returns:
        Tuple of (results_df, metrics_df)
    """
    df = load_features()
    
    feature_cols = get_feature_columns(df)
    logger.info(f"Using {len(feature_cols)} features")
    
    results = walk_forward_validation(df, feature_cols)
    
    metrics = calculate_metrics(results)
    hourly_metrics = calculate_hourly_metrics(results)
    
    save_results(results, metrics, hourly_metrics)
    
    print_forecast_summary(results, metrics)
    
    return results, metrics


if __name__ == "__main__":
    run_forecasting()

