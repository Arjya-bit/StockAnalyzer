"""
StockTrendAI - Data Preprocessing Module
Cleans data, handles missing values, and calculates technical indicators.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import config


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw stock data: handle missing values and outliers."""
    df = df.copy()

    # Drop rows where all OHLCV values are NaN
    df.dropna(how="all", subset=["Open", "High", "Low", "Close", "Volume"], inplace=True)

    # Forward-fill then back-fill remaining NaN values
    df.ffill(inplace=True)
    df.bfill(inplace=True)

    # Remove duplicate indices
    df = df[~df.index.duplicated(keep="first")]

    # Sort by date
    df.sort_index(inplace=True)

    return df


def add_sma(df: pd.DataFrame, windows: list[int] = None) -> pd.DataFrame:
    """Add Simple Moving Average indicators."""
    windows = windows or [config.SMA_SHORT_WINDOW, config.SMA_LONG_WINDOW]
    for w in windows:
        df[f"SMA_{w}"] = df["Close"].rolling(window=w).mean()
    return df


def add_ema(df: pd.DataFrame, windows: list[int] = None) -> pd.DataFrame:
    """Add Exponential Moving Average indicators."""
    windows = windows or [config.EMA_SHORT_WINDOW, config.EMA_LONG_WINDOW]
    for w in windows:
        df[f"EMA_{w}"] = df["Close"].ewm(span=w, adjust=False).mean()
    return df


def add_rsi(df: pd.DataFrame, window: int = None) -> pd.DataFrame:
    """Add Relative Strength Index indicator."""
    window = window or config.RSI_WINDOW
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))
    return df


def add_macd(df: pd.DataFrame) -> pd.DataFrame:
    """Add MACD (Moving Average Convergence Divergence) indicator."""
    ema_short = df["Close"].ewm(span=config.EMA_SHORT_WINDOW, adjust=False).mean()
    ema_long = df["Close"].ewm(span=config.EMA_LONG_WINDOW, adjust=False).mean()
    df["MACD"] = ema_short - ema_long
    df["MACD_Signal"] = df["MACD"].ewm(span=config.MACD_SIGNAL_WINDOW, adjust=False).mean()
    df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]
    return df


def add_bollinger_bands(df: pd.DataFrame, window: int = None, num_std: int = None) -> pd.DataFrame:
    """Add Bollinger Bands indicator."""
    window = window or config.BOLLINGER_WINDOW
    num_std = num_std or config.BOLLINGER_STD
    rolling_mean = df["Close"].rolling(window=window).mean()
    rolling_std = df["Close"].rolling(window=window).std()
    df["BB_Upper"] = rolling_mean + (rolling_std * num_std)
    df["BB_Middle"] = rolling_mean
    df["BB_Lower"] = rolling_mean - (rolling_std * num_std)
    return df


def add_daily_return(df: pd.DataFrame) -> pd.DataFrame:
    """Add daily return percentage."""
    df["Daily_Return"] = df["Close"].pct_change() * 100
    return df


def add_volatility(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Add rolling volatility (standard deviation of returns)."""
    df["Volatility"] = df["Close"].pct_change().rolling(window=window).std() * np.sqrt(252) * 100
    return df


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all technical indicators to the dataframe."""
    df = clean_data(df)
    df = add_sma(df)
    df = add_ema(df)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_bollinger_bands(df)
    df = add_daily_return(df)
    df = add_volatility(df)
    df.dropna(inplace=True)
    return df


def prepare_features(df: pd.DataFrame, feature_cols: list[str] = None) -> tuple[pd.DataFrame, pd.Series]:
    """Extract feature matrix and target variable."""
    feature_cols = feature_cols or config.FEATURE_COLUMNS
    available = [c for c in feature_cols if c in df.columns]
    X = df[available]
    y = df[config.TARGET_COLUMN]
    return X, y


def scale_data(X: pd.DataFrame) -> tuple[np.ndarray, MinMaxScaler]:
    """Scale features to [0, 1] range using MinMaxScaler."""
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def create_sequences(data: np.ndarray, target: np.ndarray, seq_length: int = None) -> tuple[np.ndarray, np.ndarray]:
    """Create sequences for LSTM input (samples, timesteps, features)."""
    seq_length = seq_length or config.LSTM_SEQUENCE_LENGTH
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i - seq_length:i])
        y.append(target[i])
    return np.array(X), np.array(y)


if __name__ == "__main__":
    from data_collector import fetch_historical_data
    df = fetch_historical_data("AAPL")
    df = add_all_indicators(df)
    print(f"Processed data shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(df.tail())
