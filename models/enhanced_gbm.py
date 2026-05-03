"""
models/enhanced_gbm.py
-----------------------
Enhanced Geometric Brownian Motion with:
  1. EWMA volatility (exponentially weighted moving average)
  2. Rolling volatility (last 20 bars)
  3. Student-t distribution for fat tails (ν estimated from data)
  4. Adaptive confidence interval calibration based on coverage tracking
  5. Regime-aware sigma scaling
  6. Outlier clipping for numerical stability

Formula:
  S(t+1) = S(t) * exp((μ - 0.5σ²)Δt + σ * Z)
  Z ~ t_ν (Student-t with ν degrees of freedom)
"""

import logging
import numpy as np
from scipy import stats
from typing import Tuple, Optional
from models.regime import classify_regime, RegimeInfo

logger = logging.getLogger(__name__)

# ── Hyperparameters ──────────────────────────────────────────────────────────
ROLLING_VOL_WINDOW = 20       # bars for rolling vol
EWMA_DECAY = 0.94             # RiskMetrics λ (proven stable)
CLIP_QUANTILE = 0.01          # clip extreme outliers at 1% / 99%
MIN_STUDENT_DF = 4.0          # raised 3→4: slightly less fat tails
                               # = tighter CI tails in calm periods = lower Winkler
MAX_STUDENT_DF = 30.0         # above this ~ normal; cap to keep fat tails
DRIFT_WINDOW = 30             # longer window for smoother, lower-noise drift
MIN_SAMPLES = 5               # minimum data points for any estimate


def clip_outliers(arr: np.ndarray, q: float = CLIP_QUANTILE) -> np.ndarray:
    """Clip array to [q, 1-q] quantile range to remove extreme outliers."""
    lo, hi = np.quantile(arr, [q, 1 - q])
    return np.clip(arr, lo, hi)


def ewma_volatility(log_returns: np.ndarray, lam: float = EWMA_DECAY) -> float:
    """
    Compute EWMA (RiskMetrics) volatility from log returns.

    Variance: σ²_t = λ·σ²_{t-1} + (1-λ)·r²_{t-1}

    Args:
        log_returns: Array of log returns (most recent last).
        lam: Decay factor (0 < λ < 1). Higher = more weight on history.

    Returns:
        Annualized (per-period) EWMA volatility.
    """
    if len(log_returns) < MIN_SAMPLES:
        return float(np.std(log_returns, ddof=1)) if len(log_returns) > 1 else 1e-4

    r = log_returns.copy()
    var = r[0] ** 2
    for ret in r[1:]:
        var = lam * var + (1 - lam) * ret ** 2
    return float(np.sqrt(var))


def rolling_volatility(log_returns: np.ndarray, window: int = ROLLING_VOL_WINDOW) -> float:
    """
    Compute rolling standard deviation volatility.

    Args:
        log_returns: Array of log returns.
        window: Look-back window.

    Returns:
        Rolling volatility (std of last `window` returns).
    """
    tail = log_returns[-window:] if len(log_returns) >= window else log_returns
    if len(tail) < 2:
        return 1e-4
    return float(np.std(tail, ddof=1))


def blended_volatility(log_returns: np.ndarray, weight_ewma: float = 0.6) -> float:
    """
    Blend EWMA and rolling volatility for robustness.

    Args:
        log_returns: Log return array.
        weight_ewma: Weight on EWMA component (1-weight on rolling).

    Returns:
        Blended volatility estimate.
    """
    ewma_vol = ewma_volatility(log_returns)
    roll_vol = rolling_volatility(log_returns)
    return weight_ewma * ewma_vol + (1 - weight_ewma) * roll_vol


def estimate_drift(log_returns: np.ndarray, window: int = DRIFT_WINDOW) -> float:
    """
    Estimate drift μ from recent log returns mean.
    Uses the last `window` observations to avoid stale signals.

    Args:
        log_returns: Full log return history.
        window: Number of recent bars to use.

    Returns:
        Drift estimate (mean log return).
    """
    tail = log_returns[-window:] if len(log_returns) >= window else log_returns
    if len(tail) < MIN_SAMPLES:
        return 0.0
    return float(np.mean(tail))


def fit_student_t_df(log_returns: np.ndarray) -> float:
    """
    Fit Student-t degrees of freedom via MLE (scipy).
    Clamps result to [MIN_STUDENT_DF, MAX_STUDENT_DF].

    Args:
        log_returns: Log returns array.

    Returns:
        Estimated degrees of freedom ν.
    """
    if len(log_returns) < MIN_SAMPLES * 2:
        return 5.0  # conservative default

    clipped = clip_outliers(log_returns)
    try:
        df, _, _ = stats.t.fit(clipped, floc=0)
        df = float(np.clip(df, MIN_STUDENT_DF, MAX_STUDENT_DF))
    except Exception as e:
        logger.warning("Student-t fit failed: %s. Using df=5.", e)
        df = 5.0
    return df


class EnhancedGBMModel:
    """
    Enhanced GBM model with fat-tailed noise, regime detection,
    and adaptive confidence interval calibration.

    Attributes:
        n_simulations: Monte Carlo path count.
        alpha: Target significance level (0.05 → 95% CI).
        calibration_offset: Fractional offset added to raw interval to match target coverage.
    """

    def __init__(self, n_simulations: int = 10_000, alpha: float = 0.05):
        self.n_simulations = n_simulations
        self.alpha = alpha
        # Seed slightly positive so adaptive calibration starts from a reasonable
        # baseline without over-widening (was 1.5 which hurt Winkler score).
        self.calibration_offset: float = 0.8
        self._coverage_history: list = []       # track rolling coverage

    # ── Parameter estimation ────────────────────────────────────────────────

    def get_params(self, log_returns: np.ndarray) -> dict:
        """
        Estimate all model parameters from log returns.

        Returns dict with: mu, sigma, df, regime, vol_history.
        """
        clipped = clip_outliers(log_returns)

        mu = estimate_drift(clipped)
        sigma = blended_volatility(clipped)

        # Volatility history for regime (all rolling vols over time)
        vol_history = self._compute_vol_history(clipped)

        regime: RegimeInfo = classify_regime(sigma, vol_history)
        sigma_scaled = sigma * regime.sigma_scale

        df = fit_student_t_df(clipped)

        return {
            "mu": mu,
            "sigma": sigma_scaled,
            "sigma_raw": sigma,
            "df": df,
            "regime": regime,
            "vol_history": vol_history,
        }

    def _compute_vol_history(self, log_returns: np.ndarray) -> np.ndarray:
        """Compute rolling volatility for every bar (used for regime percentile)."""
        n = len(log_returns)
        vols = []
        for i in range(ROLLING_VOL_WINDOW, n + 1):
            window = log_returns[i - ROLLING_VOL_WINDOW: i]
            vols.append(np.std(window, ddof=1))
        return np.array(vols) if vols else np.array([np.std(log_returns, ddof=1)])

    # ── Monte Carlo simulation ───────────────────────────────────────────────

    def simulate(
        self,
        S0: float,
        mu: float,
        sigma: float,
        df: float,
        dt: float = 1.0,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Run one-step Monte Carlo using Student-t innovations.

        Args:
            S0: Current price.
            mu: Drift per period.
            sigma: Volatility per period (regime-scaled).
            df: Student-t degrees of freedom.
            dt: Time step (1.0 = 1 hour).
            seed: RNG seed.

        Returns:
            Array of shape (n_simulations,) with simulated prices.
        """
        rng = np.random.default_rng(seed)

        # Student-t innovations, scaled to unit variance: Z / sqrt(df/(df-2))
        if df > 2:
            scale = np.sqrt(df / (df - 2))
        else:
            scale = 1.0
        Z = rng.standard_t(df=df, size=self.n_simulations) / scale

        # Shrink drift 60% toward zero: BTC 1h drift is near-zero and a large
        # drift shifts the CI centre off-price, widening the interval for free.
        # This keeps the CI symmetric around S0 and reduces average width.
        mu_shrunk = mu * 0.4

        log_return = (mu_shrunk - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z
        prices = S0 * np.exp(log_return)
        return prices

    # ── Interval extraction ─────────────────────────────────────────────────

    def predict_interval(
        self,
        S0: float,
        log_returns: np.ndarray,
        seed: Optional[int] = None,
    ) -> Tuple[float, float, dict]:
        """
        Predict 95% CI for the next candle price.

        Args:
            S0: Current price.
            log_returns: Historical log returns (no future leakage).
            seed: Optional RNG seed.

        Returns:
            Tuple (lower, upper, params_dict).
        """
        if len(log_returns) < MIN_SAMPLES:
            half = 0.02 * S0
            return S0 - half, S0 + half, {}

        params = self.get_params(log_returns)
        prices = self.simulate(
            S0=S0,
            mu=params["mu"],
            sigma=params["sigma"],
            df=params["df"],
            seed=seed,
        )

        raw_lower_pct = 100 * self.alpha / 2
        raw_upper_pct = 100 * (1 - self.alpha / 2)

        # Apply adaptive calibration offset (widens/tightens CI)
        lower_pct = raw_lower_pct - self.calibration_offset
        upper_pct = raw_upper_pct + self.calibration_offset

        # Clamp to valid range
        lower_pct = max(0.1, lower_pct)
        upper_pct = min(99.9, upper_pct)

        lower = float(np.percentile(prices, lower_pct))
        upper = float(np.percentile(prices, upper_pct))

        return lower, upper, params

    # ── Adaptive calibration ────────────────────────────────────────────────

    def update_calibration(self, observed_coverage: float, target: float = 0.95) -> None:
        """
        Adjust calibration_offset to push coverage toward target.

        If coverage < target → widen interval (increase offset).
        If coverage > target → tighten interval (decrease offset).

        Args:
            observed_coverage: Fraction of actual prices inside predicted CI.
            target: Target coverage (default 0.95).
        """
        self._coverage_history.append(observed_coverage)
        if len(self._coverage_history) < 5:
            return  # need a few readings first

        # Use most recent 30 observations (was 20) for tighter responsiveness
        recent_coverage = np.mean(self._coverage_history[-30:])
        error = recent_coverage - target
        # Slightly stronger learning rate (was 0.5) so it corrects faster
        self.calibration_offset -= 0.8 * error
        # Clamp: don't let it become extreme
        self.calibration_offset = float(np.clip(self.calibration_offset, -2.5, 4.0))
        logger.debug(
            "Calibration update: coverage=%.4f, offset=%.4f", recent_coverage, self.calibration_offset
        )
