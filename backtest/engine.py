"""
backtest/engine.py
-------------------
Strict walk-forward backtesting engine with zero data leakage.

Algorithm:
  For each time step i in [min_lookback, N-1]:
    1. Use only data[:i] for parameter estimation
    2. Predict CI for price at i+1
    3. Record hit/miss vs actual close[i+1]

Outputs:
  - backtest_results.jsonl  (line-delimited JSON)
  - In-memory DataFrame for metrics
"""

import json
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from models.gbm import predict_interval_baseline
from models.enhanced_gbm import EnhancedGBMModel

logger = logging.getLogger(__name__)

MIN_LOOKBACK = 30   # minimum bars before first prediction
RESULTS_FILE = Path(__file__).parent.parent / "backtest_results.jsonl"


def winkler_score(lower: np.ndarray, upper: np.ndarray, actual: np.ndarray, alpha: float = 0.05) -> float:
    """
    Compute Winkler Score — rewards narrow intervals that capture the actual.

    Score_i = (U_i - L_i) + (2/α)(L_i - Y_i) if Y_i < L_i
                                  + (2/α)(Y_i - U_i) if Y_i > U_i

    Lower is better.

    Args:
        lower: Array of lower bounds.
        upper: Array of upper bounds.
        actual: Array of actual prices.
        alpha: Significance level (0.05 → 95% CI).

    Returns:
        Mean Winkler Score.
    """
    width = upper - lower
    penalty = np.where(
        actual < lower, (2 / alpha) * (lower - actual),
        np.where(actual > upper, (2 / alpha) * (actual - upper), 0.0),
    )
    return float(np.mean(width + penalty))


def run_backtest(
    df: pd.DataFrame,
    n_simulations: int = 10_000,
    min_lookback: int = MIN_LOOKBACK,
    output_file: Optional[Path] = RESULTS_FILE,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run walk-forward backtest for both Baseline GBM and Enhanced GBM.

    Args:
        df: DataFrame with 'close' and 'log_return' columns, sorted by time.
        n_simulations: Number of Monte Carlo simulations per step.
        min_lookback: Minimum rows before making first prediction.
        output_file: Path to write JSONL results.
        verbose: Whether to log progress.

    Returns:
        DataFrame with columns:
          timestamp, lower_base, upper_base, lower_enh, upper_enh,
          actual, hit_base, hit_enh, width_base, width_enh
    """
    close = df["close"].values
    log_ret = df["log_return"].values
    timestamps = df.index

    enhanced_model = EnhancedGBMModel(n_simulations=n_simulations)
    records = []

    n = len(df)
    total_steps = n - min_lookback - 1

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fh = open(output_file, "w")
    else:
        fh = None

    # ── Walk-forward loop ────────────────────────────────────────────────────
    for i in range(min_lookback, n - 1):
        # STRICT: only data up to index i
        returns_up_to_i = log_ret[:i]          # no leakage
        S0 = close[i]
        actual = close[i + 1]
        ts = timestamps[i + 1]

        # ── Baseline GBM ─────────────────────────────────────────────────
        try:
            lb, ub = predict_interval_baseline(S0, returns_up_to_i, n_simulations=n_simulations)
        except Exception as e:
            logger.warning("Baseline failed at i=%d: %s", i, e)
            lb, ub = S0 * 0.95, S0 * 1.05

        hit_base = bool(lb <= actual <= ub)

        # ── Enhanced GBM ─────────────────────────────────────────────────
        try:
            lb_e, ub_e, _ = enhanced_model.predict_interval(S0, returns_up_to_i)
        except Exception as e:
            logger.warning("Enhanced failed at i=%d: %s", i, e)
            lb_e, ub_e = S0 * 0.95, S0 * 1.05

        hit_enh = bool(lb_e <= actual <= ub_e)

        # Adaptive calibration update every 20 steps (faster response)
        if (i - min_lookback) % 20 == 0 and len(records) >= 5:
            recent = records[-30:]
            cov = np.mean([r["hit_enh"] for r in recent])
            enhanced_model.update_calibration(cov)

        record = {
            "timestamp": ts.isoformat(),
            "lower_base": round(lb, 2),
            "upper_base": round(ub, 2),
            "lower_enh": round(lb_e, 2),
            "upper_enh": round(ub_e, 2),
            "actual": round(actual, 2),
            "hit_base": hit_base,
            "hit_enh": hit_enh,
            "width_base": round(ub - lb, 2),
            "width_enh": round(ub_e - lb_e, 2),
        }
        records.append(record)

        if fh:
            fh.write(json.dumps(record) + "\n")

        if verbose and (i - min_lookback) % 100 == 0:
            pct = (i - min_lookback) / total_steps * 100
            logger.info("Backtest progress: %.1f%% (%d/%d)", pct, i - min_lookback, total_steps)

    if fh:
        fh.close()

    result_df = pd.DataFrame(records)
    if not result_df.empty:
        result_df["timestamp"] = pd.to_datetime(result_df["timestamp"], utc=True)
        result_df = result_df.set_index("timestamp")

    logger.info("Backtest complete. %d predictions generated.", len(result_df))
    return result_df


def compute_metrics(result_df: pd.DataFrame) -> dict:
    """
    Compute coverage, average width, and Winkler score for both models.

    Args:
        result_df: Output DataFrame from run_backtest().

    Returns:
        Dict with metrics for 'baseline' and 'enhanced'.
    """
    if result_df.empty:
        return {}

    actual = result_df["actual"].values

    # Baseline
    cov_base = float(result_df["hit_base"].mean())
    width_base = float(result_df["width_base"].mean())
    winkler_base = winkler_score(
        result_df["lower_base"].values,
        result_df["upper_base"].values,
        actual,
    )

    # Enhanced
    cov_enh = float(result_df["hit_enh"].mean())
    width_enh = float(result_df["width_enh"].mean())
    winkler_enh = winkler_score(
        result_df["lower_enh"].values,
        result_df["upper_enh"].values,
        actual,
    )

    return {
        "baseline": {
            "coverage": round(cov_base, 4),
            "avg_width": round(width_base, 2),
            "winkler": round(winkler_base, 2),
        },
        "enhanced": {
            "coverage": round(cov_enh, 4),
            "avg_width": round(width_enh, 2),
            "winkler": round(winkler_enh, 2),
        },
    }


def load_backtest_results(path: Path = RESULTS_FILE) -> pd.DataFrame:
    """Load previously saved backtest results from JSONL file."""
    if not path.exists():
        return pd.DataFrame()
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.set_index("timestamp")
