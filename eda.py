"""
StockTrendAI - Exploratory Data Analysis Module
Visualizes trends, correlations, and distributions in stock data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

OUTPUT_DIR = "eda_output"


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_price_history(df: pd.DataFrame, symbol: str):
    """Plot stock closing price over time with moving averages."""
    ensure_output_dir()
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df.index, df["Close"], label="Close Price", linewidth=1.5)

    if "SMA_20" in df.columns:
        ax.plot(df.index, df["SMA_20"], label="SMA 20", linestyle="--", alpha=0.8)
    if "SMA_50" in df.columns:
        ax.plot(df.index, df["SMA_50"], label="SMA 50", linestyle="--", alpha=0.8)

    ax.set_title(f"{symbol} - Price History with Moving Averages")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/{symbol}_price_history.png", dpi=150)
    plt.close()


def plot_volume(df: pd.DataFrame, symbol: str):
    """Plot trading volume over time."""
    ensure_output_dir()
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(df.index, df["Volume"], color="steelblue", alpha=0.7, width=1)
    ax.set_title(f"{symbol} - Trading Volume")
    ax.set_xlabel("Date")
    ax.set_ylabel("Volume")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/{symbol}_volume.png", dpi=150)
    plt.close()


def plot_technical_indicators(df: pd.DataFrame, symbol: str):
    """Plot RSI, MACD, and Bollinger Bands."""
    ensure_output_dir()
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

    # Bollinger Bands
    ax = axes[0]
    ax.plot(df.index, df["Close"], label="Close", linewidth=1)
    if "BB_Upper" in df.columns:
        ax.plot(df.index, df["BB_Upper"], label="BB Upper", linestyle="--", alpha=0.6)
        ax.plot(df.index, df["BB_Lower"], label="BB Lower", linestyle="--", alpha=0.6)
        ax.fill_between(df.index, df["BB_Upper"], df["BB_Lower"], alpha=0.1)
    ax.set_title(f"{symbol} - Bollinger Bands")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # RSI
    ax = axes[1]
    if "RSI" in df.columns:
        ax.plot(df.index, df["RSI"], color="purple", linewidth=1)
        ax.axhline(y=70, color="red", linestyle="--", alpha=0.5)
        ax.axhline(y=30, color="green", linestyle="--", alpha=0.5)
        ax.fill_between(df.index, 70, df["RSI"], where=df["RSI"] >= 70, alpha=0.2, color="red")
        ax.fill_between(df.index, 30, df["RSI"], where=df["RSI"] <= 30, alpha=0.2, color="green")
    ax.set_title(f"{symbol} - RSI")
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)

    # MACD
    ax = axes[2]
    if "MACD" in df.columns:
        ax.plot(df.index, df["MACD"], label="MACD", linewidth=1)
        ax.plot(df.index, df["MACD_Signal"], label="Signal", linewidth=1)
        colors = ["green" if v >= 0 else "red" for v in df["MACD_Histogram"]]
        ax.bar(df.index, df["MACD_Histogram"], color=colors, alpha=0.5, width=1)
    ax.set_title(f"{symbol} - MACD")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/{symbol}_technical_indicators.png", dpi=150)
    plt.close()


def plot_correlation_matrix(df: pd.DataFrame, symbol: str):
    """Plot correlation heatmap of features."""
    ensure_output_dir()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title(f"{symbol} - Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/{symbol}_correlation.png", dpi=150)
    plt.close()


def plot_daily_returns_distribution(df: pd.DataFrame, symbol: str):
    """Plot distribution of daily returns."""
    ensure_output_dir()
    if "Daily_Return" not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    df["Daily_Return"].hist(bins=50, ax=ax, color="steelblue", edgecolor="black", alpha=0.7)
    ax.axvline(x=0, color="red", linestyle="--")
    ax.set_title(f"{symbol} - Daily Returns Distribution")
    ax.set_xlabel("Daily Return (%)")
    ax.set_ylabel("Frequency")
    ax.grid(True, alpha=0.3)

    # Add statistics annotation
    mean_ret = df["Daily_Return"].mean()
    std_ret = df["Daily_Return"].std()
    ax.annotate(f"Mean: {mean_ret:.3f}%\nStd: {std_ret:.3f}%",
                xy=(0.02, 0.95), xycoords="axes fraction",
                fontsize=10, verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/{symbol}_returns_dist.png", dpi=150)
    plt.close()


def plot_candlestick_simple(df: pd.DataFrame, symbol: str, last_n: int = 60):
    """Plot a simple candlestick-style chart for recent data."""
    ensure_output_dir()
    recent = df.tail(last_n).copy()
    fig, ax = plt.subplots(figsize=(14, 6))

    up = recent[recent["Close"] >= recent["Open"]]
    down = recent[recent["Close"] < recent["Open"]]

    ax.bar(up.index, up["Close"] - up["Open"], bottom=up["Open"], color="green", width=0.8)
    ax.bar(up.index, up["High"] - up["Close"], bottom=up["Close"], color="green", width=0.2)
    ax.bar(up.index, up["Low"] - up["Open"], bottom=up["Open"], color="green", width=0.2)

    ax.bar(down.index, down["Close"] - down["Open"], bottom=down["Open"], color="red", width=0.8)
    ax.bar(down.index, down["High"] - down["Open"], bottom=down["Open"], color="red", width=0.2)
    ax.bar(down.index, down["Low"] - down["Close"], bottom=down["Close"], color="red", width=0.2)

    ax.set_title(f"{symbol} - Candlestick Chart (Last {last_n} Days)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/{symbol}_candlestick.png", dpi=150)
    plt.close()


def generate_summary_stats(df: pd.DataFrame, symbol: str) -> dict:
    """Generate summary statistics for the dataset."""
    stats = {
        "symbol": symbol,
        "records": len(df),
        "date_range": f"{df.index.min().date()} to {df.index.max().date()}",
        "price_min": round(df["Close"].min(), 2),
        "price_max": round(df["Close"].max(), 2),
        "price_mean": round(df["Close"].mean(), 2),
        "avg_volume": int(df["Volume"].mean()),
        "total_return_pct": round(
            ((df["Close"].iloc[-1] - df["Close"].iloc[0]) / df["Close"].iloc[0]) * 100, 2
        ),
    }
    if "Daily_Return" in df.columns:
        stats["avg_daily_return"] = round(df["Daily_Return"].mean(), 4)
        stats["daily_return_std"] = round(df["Daily_Return"].std(), 4)
    if "RSI" in df.columns:
        stats["current_rsi"] = round(df["RSI"].iloc[-1], 2)
    return stats


def run_full_eda(df: pd.DataFrame, symbol: str) -> dict:
    """Run complete EDA and save all plots."""
    print(f"Running EDA for {symbol}...")
    plot_price_history(df, symbol)
    plot_volume(df, symbol)
    plot_technical_indicators(df, symbol)
    plot_correlation_matrix(df, symbol)
    plot_daily_returns_distribution(df, symbol)
    plot_candlestick_simple(df, symbol)
    stats = generate_summary_stats(df, symbol)
    print(f"EDA complete for {symbol}. Charts saved to {OUTPUT_DIR}/")
    return stats


if __name__ == "__main__":
    from data_collector import fetch_historical_data
    from data_preprocessor import add_all_indicators

    df = fetch_historical_data("AAPL")
    df = add_all_indicators(df)
    stats = run_full_eda(df, "AAPL")
    for k, v in stats.items():
        print(f"  {k}: {v}")
