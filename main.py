"""
main.py
--------
Entry point for the BTC Forecaster system.

Usage:
  python main.py --mode backtest   # Run backtest + compute metrics
  python main.py --mode predict    # Run single live prediction
  python main.py --mode dashboard  # Launch Streamlit dashboard
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# ── Logging setup ──────────────────────────────────────────────────────────
LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "btc_forecaster.log"),
    ],
)
logger = logging.getLogger(__name__)


def run_backtest_mode():
    """Run full walk-forward backtest and print metrics."""
    from data.fetcher import get_backtest_data
    from backtest.engine import run_backtest, compute_metrics

    logger.info("Fetching backtest data (720 candles)...")
    df = get_backtest_data(limit=720)
    logger.info("Data fetched: %d rows, %s to %s", len(df), df.index[0], df.index[-1])

    logger.info("Running backtest (this may take a few minutes)...")
    result_df = run_backtest(df, n_simulations=10_000)

    metrics = compute_metrics(result_df)

    print("\n" + "=" * 60)
    print("  BACKTEST RESULTS")
    print("=" * 60)
    print(f"\n{'Model':<20} {'Coverage':>10} {'Avg Width':>12} {'Winkler':>12}")
    print("-" * 60)
    for model_name, m in metrics.items():
        print(
            f"{model_name.capitalize():<20} {m['coverage']:>10.4f} "
            f"${m['avg_width']:>11,.2f} {m['winkler']:>12,.2f}"
        )
    print("=" * 60)
    print(f"\nResults saved to: backtest_results.jsonl")
    print(f"Full metrics:\n{json.dumps(metrics, indent=2)}")
    return metrics


def run_predict_mode():
    """Run a single live prediction."""
    from data.fetcher import get_live_data
    from simulation.predictor import predict_next_candle

    logger.info("Fetching live data (500 candles)...")
    df = get_live_data(limit=500)

    logger.info("Generating prediction...")
    result = predict_next_candle(df)

    print("\n" + "=" * 60)
    print("  LIVE PREDICTION — 1 HOUR AHEAD")
    print("=" * 60)
    print(f"  Timestamp:        {result['timestamp'].strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"  Current Price:    ${result['current_price']:>10,.2f}")
    print(f"\n  Baseline GBM:")
    print(f"    Lower (2.5%):   ${result['lower_base']:>10,.2f}")
    print(f"    Upper (97.5%):  ${result['upper_base']:>10,.2f}")
    print(f"    Width:          ${result['upper_base'] - result['lower_base']:>10,.2f}")
    print(f"\n  Enhanced GBM:")
    print(f"    Lower (2.5%):   ${result['lower_enh']:>10,.2f}")
    print(f"    Upper (97.5%):  ${result['upper_enh']:>10,.2f}")
    print(f"    Width:          ${result['upper_enh'] - result['lower_enh']:>10,.2f}")
    print(f"\n  Model Parameters:")
    print(f"    Regime:         {result['regime']}")
    print(f"    Volatility (σ): {result['sigma']:.6f}")
    print(f"    Drift (μ):      {result['mu']:.6f}")
    print(f"    Student-t df:   {result['df']:.2f}")
    print(f"    Vol Percentile: {result['vol_percentile']:.1f}%")
    print("=" * 60)
    return result


def run_dashboard_mode():
    """Launch the Streamlit dashboard."""
    import subprocess
    dashboard_path = Path(__file__).parent / "dashboard" / "app.py"
    logger.info("Launching Streamlit dashboard at %s", dashboard_path)
    subprocess.run(["streamlit", "run", str(dashboard_path)], check=True)


def main():
    parser = argparse.ArgumentParser(
        description="BTC Forecaster — GBM Monte Carlo Prediction System"
    )
    parser.add_argument(
        "--mode",
        choices=["backtest", "predict", "dashboard"],
        default="predict",
        help="Run mode: backtest | predict | dashboard",
    )
    args = parser.parse_args()

    if args.mode == "backtest":
        run_backtest_mode()
    elif args.mode == "predict":
        run_predict_mode()
    elif args.mode == "dashboard":
        run_dashboard_mode()


if __name__ == "__main__":
    main()
