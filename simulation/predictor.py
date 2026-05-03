"""
simulation/predictor.py
------------------------
Live prediction module for the next 1-hour BTC price interval.
Persists predictions to SQLite for historical tracking.
"""

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from models.enhanced_gbm import EnhancedGBMModel
from models.gbm import predict_interval_baseline

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "data" / "predictions.db"

# Singleton enhanced model (preserves calibration state across calls)
_enhanced_model = EnhancedGBMModel(n_simulations=10_000)


def _init_db(db_path: Path = DB_PATH) -> None:
    """Initialize SQLite schema if not already created."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT NOT NULL,
            current_price REAL NOT NULL,
            lower_base  REAL,
            upper_base  REAL,
            lower_enh   REAL,
            upper_enh   REAL,
            actual      REAL,
            hit_base    INTEGER,
            hit_enh     INTEGER,
            regime      TEXT,
            sigma       REAL,
            mu          REAL,
            df          REAL
        )
    """)
    conn.commit()
    conn.close()


def save_prediction(
    ts: datetime,
    current_price: float,
    lower_base: float,
    upper_base: float,
    lower_enh: float,
    upper_enh: float,
    regime: str = "",
    sigma: float = 0.0,
    mu: float = 0.0,
    df: float = 5.0,
    db_path: Path = DB_PATH,
) -> None:
    """Persist a prediction record to SQLite."""
    _init_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """INSERT INTO predictions
           (timestamp, current_price, lower_base, upper_base, lower_enh, upper_enh,
            regime, sigma, mu, df)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            ts.isoformat(), current_price,
            lower_base, upper_base, lower_enh, upper_enh,
            regime, sigma, mu, df,
        ),
    )
    conn.commit()
    conn.close()
    logger.info("Prediction saved at %s", ts.isoformat())


def update_actual(ts: datetime, actual_price: float, db_path: Path = DB_PATH) -> None:
    """Update actual price and compute hit flag when candle closes."""
    _init_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """UPDATE predictions
           SET actual = ?,
               hit_base = CASE WHEN ? BETWEEN lower_base AND upper_base THEN 1 ELSE 0 END,
               hit_enh  = CASE WHEN ? BETWEEN lower_enh  AND upper_enh  THEN 1 ELSE 0 END
           WHERE timestamp = ?""",
        (actual_price, actual_price, actual_price, ts.isoformat()),
    )
    conn.commit()
    conn.close()


def load_prediction_history(db_path: Path = DB_PATH, limit: int = 100) -> pd.DataFrame:
    """Load recent prediction history from SQLite."""
    if not db_path.exists():
        return pd.DataFrame()
    _init_db(db_path)
    conn = sqlite3.connect(db_path)
    df = pd.read_sql(
        f"SELECT * FROM predictions ORDER BY id DESC LIMIT {limit}", conn
    )
    conn.close()
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def predict_next_candle(df: pd.DataFrame) -> dict:
    """
    Generate next-candle prediction using both models.

    Args:
        df: Live OHLCV DataFrame with 'close' and 'log_return' columns.

    Returns:
        Dict with prediction details, params, and regime info.
    """
    log_returns = df["log_return"].dropna().values
    S0 = float(df["close"].iloc[-1])
    ts = datetime.now(tz=timezone.utc)

    # Baseline
    lb_base, ub_base = predict_interval_baseline(S0, log_returns)

    # Enhanced
    lb_enh, ub_enh, params = _enhanced_model.predict_interval(S0, log_returns)
    regime = params.get("regime")
    regime_name = regime.name if regime else "Unknown"
    sigma = params.get("sigma", 0.0)
    mu = params.get("mu", 0.0)
    df_val = params.get("df", 5.0)

    result = {
        "timestamp": ts,
        "current_price": S0,
        "lower_base": round(lb_base, 2),
        "upper_base": round(ub_base, 2),
        "lower_enh": round(lb_enh, 2),
        "upper_enh": round(ub_enh, 2),
        "regime": regime_name,
        "sigma": round(sigma, 6),
        "mu": round(mu, 6),
        "df": round(df_val, 2),
        "vol_percentile": regime.vol_percentile if regime else 50.0,
        "last_10_returns": log_returns[-10:].tolist() if len(log_returns) >= 10 else log_returns.tolist(),
    }

    # Persist to SQLite
    try:
        save_prediction(
            ts=ts,
            current_price=S0,
            lower_base=lb_base,
            upper_base=ub_base,
            lower_enh=lb_enh,
            upper_enh=ub_enh,
            regime=regime_name,
            sigma=sigma,
            mu=mu,
            df=df_val,
        )
    except Exception as e:
        logger.warning("Failed to persist prediction: %s", e)

    return result
