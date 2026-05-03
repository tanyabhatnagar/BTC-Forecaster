"""
models/gbm.py
-------------
Baseline Geometric Brownian Motion model.

GBM: S(t+Δt) = S(t) * exp((μ - 0.5σ²)Δt + σ√Δt * Z)
     Z ~ N(0, 1)  [standard normal]

This is the baseline model used for comparison. Uses:
  - Simple rolling mean for drift
  - Simple rolling std for volatility
  - Standard normal distribution for Z
"""

import numpy as np
from typing import Tuple


def estimate_baseline_params(log_returns: np.ndarray) -> Tuple[float, float]:
    """
    Estimate drift (μ) and volatility (σ) from log returns.

    Args:
        log_returns: Array of historical log returns.

    Returns:
        Tuple of (mu, sigma).
    """
    mu = float(np.mean(log_returns))
    sigma = float(np.std(log_returns, ddof=1))
    return mu, sigma


def simulate_gbm(
    S0: float,
    mu: float,
    sigma: float,
    n_simulations: int = 10_000,
    dt: float = 1.0,
    seed: int = None,
) -> np.ndarray:
    """
    Run Monte Carlo GBM simulation for one step.

    Args:
        S0: Current price.
        mu: Drift per period.
        sigma: Volatility per period.
        n_simulations: Number of simulations.
        dt: Time step fraction (1.0 = 1 period).
        seed: Optional RNG seed.

    Returns:
        Array of shape (n_simulations,) with simulated next prices.
    """
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_simulations)
    log_return = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z
    prices = S0 * np.exp(log_return)
    return prices


def predict_interval_baseline(
    S0: float,
    log_returns: np.ndarray,
    n_simulations: int = 10_000,
    alpha: float = 0.05,
    seed: int = None,
) -> Tuple[float, float]:
    """
    Predict 95% CI using baseline GBM.

    Args:
        S0: Current price.
        log_returns: Historical log returns.
        n_simulations: Number of Monte Carlo paths.
        alpha: Significance level (0.05 → 95% CI).
        seed: Optional RNG seed.

    Returns:
        Tuple (lower_bound, upper_bound).
    """
    mu, sigma = estimate_baseline_params(log_returns)
    prices = simulate_gbm(S0, mu, sigma, n_simulations, seed=seed)
    lower = float(np.percentile(prices, 100 * alpha / 2))
    upper = float(np.percentile(prices, 100 * (1 - alpha / 2)))
    return lower, upper
