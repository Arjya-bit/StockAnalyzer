"""
StockTrendAI - Main Entry Point
Complete pipeline: data collection -> preprocessing -> EDA -> model training -> evaluation.
"""

import argparse
import sys

import config
from data_collector import fetch_historical_data, fetch_multiple_stocks
from data_preprocessor import add_all_indicators
from eda import run_full_eda
from models import train_pipeline
from model_evaluator import generate_evaluation_report


def run_pipeline(symbol: str, period: str = None, skip_eda: bool = False, skip_training: bool = False):
    """Run the complete StockTrendAI pipeline for a given stock symbol."""
    period = period or config.DATA_PERIOD
    print(f"\n{'='*60}")
    print(f"  StockTrendAI Pipeline - {symbol}")
    print(f"{'='*60}")

    # Step 1: Data Collection
    print(f"\n[1/4] Fetching historical data for {symbol} ({period})...")
    df = fetch_historical_data(symbol, period=period)
    print(f"  Fetched {len(df)} records from {df.index.min().date()} to {df.index.max().date()}")

    # Step 2: Data Preprocessing
    print(f"\n[2/4] Preprocessing data and calculating technical indicators...")
    df = add_all_indicators(df)
    print(f"  Processed data: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"  Features: {list(df.columns)}")

    # Step 3: EDA
    if not skip_eda:
        print(f"\n[3/4] Running Exploratory Data Analysis...")
        stats = run_full_eda(df, symbol)
        print("  Summary:")
        for k, v in stats.items():
            print(f"    {k}: {v}")
    else:
        print(f"\n[3/4] Skipping EDA (--skip-eda)")

    # Step 4: Model Training & Evaluation
    if not skip_training:
        print(f"\n[4/4] Training ML models...")
        results = train_pipeline(df)
        report = generate_evaluation_report(results, symbol)
        print(report)
    else:
        print(f"\n[4/4] Skipping model training (--skip-training)")

    print(f"\n{'='*60}")
    print(f"  Pipeline complete for {symbol}!")
    print(f"{'='*60}")
    print(f"\nTo launch the dashboard:")
    print(f"  streamlit run dashboard.py")


def run_multi_stock(symbols: list[str], period: str = None):
    """Run pipeline for multiple stocks."""
    for sym in symbols:
        try:
            run_pipeline(sym, period=period)
        except Exception as e:
            print(f"\nError processing {sym}: {e}")
            continue


def main():
    parser = argparse.ArgumentParser(description="StockTrendAI - Stock Market Forecasting Model")
    parser.add_argument("--symbol", "-s", type=str, default="AAPL",
                        help="Stock symbol to analyze (default: AAPL)")
    parser.add_argument("--symbols", nargs="+",
                        help="Multiple stock symbols to analyze")
    parser.add_argument("--period", "-p", type=str, default=None,
                        help="Data period (e.g., 6mo, 1y, 2y, 5y)")
    parser.add_argument("--skip-eda", action="store_true",
                        help="Skip EDA visualizations")
    parser.add_argument("--skip-training", action="store_true",
                        help="Skip model training")
    parser.add_argument("--dashboard", action="store_true",
                        help="Launch Streamlit dashboard")

    args = parser.parse_args()

    if args.dashboard:
        import subprocess
        subprocess.run([sys.executable, "-m", "streamlit", "run", "dashboard.py"])
        return

    if args.symbols:
        run_multi_stock(args.symbols, period=args.period)
    else:
        run_pipeline(args.symbol, period=args.period,
                     skip_eda=args.skip_eda, skip_training=args.skip_training)


if __name__ == "__main__":
    main()
