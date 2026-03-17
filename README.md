# StockTrendAI - Stock Market Forecasting Model

An ML-powered stock market analysis and forecasting system with live real-time analysis capabilities.

## Features

- **Data Collection**: Automated historical and live stock data fetching via Yahoo Finance API
- **Technical Indicators**: SMA, EMA, RSI, MACD, Bollinger Bands, Volatility
- **ML Models**: LSTM (Deep Learning) and Random Forest for price prediction
- **Exploratory Data Analysis**: Comprehensive visualizations including candlestick charts, correlation matrices, and return distributions
- **Model Evaluation**: RMSE, MAE, R2, MAPE metrics with residual analysis and hyperparameter tuning
- **Interactive Dashboard**: Streamlit-based real-time dashboard with live analysis mode and buy/sell/hold signals

## Project Structure

```
StockAnalyzer/
├── config.py              # Configuration and hyperparameters
├── data_collector.py      # Yahoo Finance data fetching (historical + live)
├── data_preprocessor.py   # Data cleaning and technical indicator calculation
├── eda.py                 # Exploratory data analysis and visualization
├── models.py              # LSTM and Random Forest model implementations
├── model_evaluator.py     # Model evaluation, tuning, and reporting
├── dashboard.py           # Streamlit interactive dashboard
├── main.py                # Main pipeline entry point
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run Full Pipeline
```bash
# Analyze a single stock
python main.py --symbol AAPL --period 2y

# Analyze multiple stocks
python main.py --symbols AAPL GOOGL MSFT TSLA

# Skip EDA or training
python main.py --symbol AAPL --skip-eda
python main.py --symbol AAPL --skip-training
```

### Launch Dashboard
```bash
streamlit run dashboard.py
# or
python main.py --dashboard
```

### Dashboard Features

- **Historical Analysis Mode**: View candlestick charts with technical indicators and ML predictions
- **Live Real-Time Mode**: Monitor intraday price movements with auto-refresh and real-time buy/sell/hold signals

## Models

### LSTM (Long Short-Term Memory)
- 2-layer LSTM with dropout regularization
- Sequence-based learning on 60-day windows
- Early stopping and learning rate scheduling

### Random Forest
- 200 estimators with depth-limited trees
- Feature importance analysis
- TimeSeriesSplit cross-validation for hyperparameter tuning

## Technical Indicators

| Indicator | Description |
|-----------|-------------|
| SMA (20, 50) | Simple Moving Average |
| EMA (12, 26) | Exponential Moving Average |
| RSI (14) | Relative Strength Index |
| MACD | Moving Average Convergence Divergence |
| Bollinger Bands | Price volatility bands |
| Daily Return | Percentage daily price change |
| Volatility | Annualized rolling standard deviation |

## Disclaimer

This project is for **educational purposes only**. It is not intended as financial advice. Stock market predictions are inherently uncertain, and past performance does not guarantee future results.
