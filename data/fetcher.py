"""
data/fetcher.py
---------------
Fetches BTCUSDT 1-hour candle data from Binance Vision public API.
No API key required.
"""

import logging
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

BINANCE_API = "https://data-api.binance.vision/api/v3/klines"
SYMBOL = "BTCUSDT"
INTERVAL = "1h"

COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_asset_volume", "num_trades",
    "taker_buy_base_vol", "taker_buy_quote_vol", "ignore"
]


def fetch_candles(limit: int = 500, symbol: str = SYMBOL) -> pd.DataFrame:
    """
    Fetch OHLCV candles from Binance Vision API.

    Args:
        limit: Number of candles to fetch (max 1000).
        symbol: Trading pair, e.g. 'BTCUSDT'.

    Returns:
        DataFrame with parsed OHLCV data indexed by open_time (UTC datetime).
    """
    params = {"symbol": symbol, "interval": INTERVAL, "limit": limit}
    try:
        resp = requests.get(BINANCE_API, params=params, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as e:
        logger.error("Failed to fetch candles: %s", e)
        raise

    raw = resp.json()
    if not raw:
        raise ValueError("Empty response from Binance API.")

    df = pd.DataFrame(raw, columns=COLUMNS)

    # Convert types
    numeric_cols = ["open", "high", "low", "close", "volume",
                    "quote_asset_volume", "taker_buy_base_vol", "taker_buy_quote_vol"]
    df[numeric_cols] = df[numeric_cols].astype(float)
    df["num_trades"] = df["num_trades"].astype(int)

    # Convert ms timestamps to UTC datetime
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)

    df = df.set_index("open_time").sort_index()
    df = df[["open", "high", "low", "close", "volume"]].copy()

    logger.info("Fetched %d candles for %s. Latest: %s", len(df), symbol, df.index[-1])
    return df


def compute_log_returns(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """
    Compute log returns: r_t = log(P_t / P_{t-1}).
    Drops the first NaN row.

    Args:
        df: OHLCV DataFrame.
        price_col: Column to use for return computation.

    Returns:
        DataFrame with added 'log_return' column (NaN row dropped).
    """
    df = df.copy()
    df["log_return"] = np.log(df[price_col] / df[price_col].shift(1))
    df = df.dropna(subset=["log_return"])
    return df


def get_live_data(limit: int = 500) -> pd.DataFrame:
    """Fetch live data and compute log returns."""
    df = fetch_candles(limit=limit)
    df = compute_log_returns(df)
    return df


def get_backtest_data(limit: int = 720) -> pd.DataFrame:
    """Fetch data for backtesting (30 days of hourly candles)."""
    df = fetch_candles(limit=limit)
    df = compute_log_returns(df)
    return df
