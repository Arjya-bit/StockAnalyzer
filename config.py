"""
StockTrendAI Configuration
"""

# Default stock symbols for analysis
DEFAULT_SYMBOLS = ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA"]

# Data collection settings
DATA_PERIOD = "2y"  # 2 years of historical data
DATA_INTERVAL = "1d"  # Daily intervals
LIVE_INTERVAL = "1m"  # 1-minute intervals for live data

# Technical indicator parameters
SMA_SHORT_WINDOW = 20
SMA_LONG_WINDOW = 50
EMA_SHORT_WINDOW = 12
EMA_LONG_WINDOW = 26
RSI_WINDOW = 14
MACD_SIGNAL_WINDOW = 9
BOLLINGER_WINDOW = 20
BOLLINGER_STD = 2

# Model parameters
LSTM_SEQUENCE_LENGTH = 60
LSTM_EPOCHS = 50
LSTM_BATCH_SIZE = 32
LSTM_UNITS = [128, 64]
LSTM_DROPOUT = 0.2

RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = 15
RF_RANDOM_STATE = 42

# Train/test split
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1

# Feature columns for model training
FEATURE_COLUMNS = [
    "Open", "High", "Low", "Close", "Volume",
    "SMA_20", "SMA_50", "EMA_12", "EMA_26",
    "RSI", "MACD", "MACD_Signal", "MACD_Histogram",
    "BB_Upper", "BB_Middle", "BB_Lower",
    "Daily_Return", "Volatility",
]

TARGET_COLUMN = "Close"

# Dashboard settings
DASHBOARD_REFRESH_SECONDS = 60
CHART_HEIGHT = 500
