"""
StockTrendAI - Data Collection Module
Fetches historical and live stock data from Yahoo Finance API.
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import config


def fetch_historical_data(symbol: str, period: str = None, interval: str = None) -> pd.DataFrame:
    """Fetch historical stock data for a given symbol."""
    period = period or config.DATA_PERIOD
    interval = interval or config.DATA_INTERVAL

    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval)

    if df.empty:
        raise ValueError(f"No data found for symbol: {symbol}")

    df.index = pd.to_datetime(df.index)
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df["Symbol"] = symbol
    return df


def fetch_live_data(symbol: str, period: str = "1d", interval: str = None) -> pd.DataFrame:
    """Fetch live/intraday stock data for real-time analysis."""
    interval = interval or config.LIVE_INTERVAL

    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval)

    if df.empty:
        raise ValueError(f"No live data found for symbol: {symbol}")

    df.index = pd.to_datetime(df.index)
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df["Symbol"] = symbol
    return df


def fetch_multiple_stocks(symbols: list[str], period: str = None, interval: str = None) -> dict[str, pd.DataFrame]:
    """Fetch historical data for multiple stock symbols."""
    data = {}
    for symbol in symbols:
        try:
            data[symbol] = fetch_historical_data(symbol, period, interval)
            print(f"Fetched data for {symbol}: {len(data[symbol])} records")
        except ValueError as e:
            print(f"Warning: {e}")
    return data


def get_stock_info(symbol: str) -> dict:
    """Get company information for a stock symbol."""
    ticker = yf.Ticker(symbol)
    return ticker.info


def fetch_latest_price(symbol: str) -> dict:
    """Fetch the latest price and basic stats for a symbol."""
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period="5d")
    if hist.empty:
        return {}

    latest = hist.iloc[-1]
    prev_close = hist.iloc[-2]["Close"] if len(hist) > 1 else latest["Close"]
    change = latest["Close"] - prev_close
    change_pct = (change / prev_close) * 100

    return {
        "symbol": symbol,
        "price": round(latest["Close"], 2),
        "open": round(latest["Open"], 2),
        "high": round(latest["High"], 2),
        "low": round(latest["Low"], 2),
        "volume": int(latest["Volume"]),
        "change": round(change, 2),
        "change_pct": round(change_pct, 2),
        "timestamp": str(hist.index[-1]),
    }


def validate_symbol(symbol: str) -> bool:
    """Check if a stock symbol is valid."""
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="5d")
        return not hist.empty
    except Exception:
        return False


if __name__ == "__main__":
    # Quick test
    for sym in config.DEFAULT_SYMBOLS[:2]:
        info = fetch_latest_price(sym)
        print(f"{sym}: ${info.get('price', 'N/A')} ({info.get('change_pct', 'N/A')}%)")
