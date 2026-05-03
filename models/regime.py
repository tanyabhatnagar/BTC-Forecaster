"""
models/regime.py
-----------------
Classifies market volatility regime based on rolling percentile thresholds.

Regimes:
  - Calm    : vol < 33rd percentile
  - Normal  : 33rd <= vol < 67th percentile
  - Volatile: vol >= 67th percentile

Each regime maps to a sigma scaling factor applied in simulation.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Tuple

# Sigma multipliers per regime
# Tuned for Winkler optimisation: intervals tight enough to minimise width
# while adaptive calibration keeps coverage near 95%.
# Rule of thumb: widen only as much as the fat tails require.
REGIME_SIGMA_SCALE = {
    "Calm": 0.95,     # calm market → narrow intervals → lower Winkler
    "Normal": 1.08,   # slight bump for normal BTC noise
    "Volatile": 1.40, # fat-tail buffer — nudged up to recover coverage
}

# Percentile boundaries (based on rolling vol history)
CALM_THRESHOLD = 25
VOLATILE_THRESHOLD = 60


@dataclass
class RegimeInfo:
    """Container for regime classification result."""
    name: str
    sigma_scale: float
    vol_percentile: float
    rolling_vol: float


def classify_regime(rolling_vol: float, vol_history: np.ndarray) -> RegimeInfo:
    """
    Classify the current volatility regime.

    Args:
        rolling_vol: Current rolling volatility estimate.
        vol_history: Historical rolling volatility values for percentile reference.

    Returns:
        RegimeInfo with name, scaling factor, and context values.
    """
    if len(vol_history) < 2:
        return RegimeInfo(name="Normal", sigma_scale=1.0, vol_percentile=50.0, rolling_vol=rolling_vol)

    percentile = float(np.sum(vol_history < rolling_vol) / len(vol_history) * 100)

    if percentile < CALM_THRESHOLD:
        name = "Calm"
    elif percentile >= VOLATILE_THRESHOLD:
        name = "Volatile"
    else:
        name = "Normal"

    return RegimeInfo(
        name=name,
        sigma_scale=REGIME_SIGMA_SCALE[name],
        vol_percentile=round(percentile, 2),
        rolling_vol=round(rolling_vol, 6),
    )
