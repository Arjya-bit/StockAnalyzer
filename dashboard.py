"""
StockTrendAI - Interactive Streamlit Dashboard
Real-time stock analysis with ML-powered predictions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import os
import joblib

import config
from data_collector import fetch_historical_data, fetch_live_data, fetch_latest_price, validate_symbol
from data_preprocessor import add_all_indicators, prepare_features, scale_data, create_sequences

# ── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="StockTrendAI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("StockTrendAI - Stock Market Forecasting")
st.markdown("*Real-time stock analysis powered by LSTM & Random Forest models*")


# ── Sidebar ──────────────────────────────────────────────────────────────────

st.sidebar.header("Settings")

symbol = st.sidebar.text_input("Stock Symbol", value="AAPL").upper().strip()
period = st.sidebar.selectbox("Historical Period", ["6mo", "1y", "2y", "5y"], index=2)
analysis_mode = st.sidebar.radio("Analysis Mode", ["Historical Analysis", "Live Real-Time"])

st.sidebar.markdown("---")
st.sidebar.subheader("Model Settings")
model_choice = st.sidebar.selectbox("Prediction Model", ["Random Forest", "LSTM", "Both"])
show_indicators = st.sidebar.multiselect(
    "Technical Indicators",
    ["SMA", "EMA", "Bollinger Bands", "RSI", "MACD"],
    default=["SMA", "RSI"],
)

auto_refresh = False
if analysis_mode == "Live Real-Time":
    auto_refresh = st.sidebar.checkbox("Auto-refresh (60s)", value=True)


# ── Helper Functions ─────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def load_historical(sym: str, per: str) -> pd.DataFrame:
    df = fetch_historical_data(sym, period=per)
    df = add_all_indicators(df)
    return df


def load_models():
    """Load saved models if available."""
    models = {}
    if os.path.exists("models/rf_model.joblib"):
        models["rf"] = joblib.load("models/rf_model.joblib")
        models["rf_scaler"] = joblib.load("models/rf_scaler.joblib")
    if os.path.exists("models/lstm_model.keras"):
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
        import tensorflow as tf
        models["lstm"] = tf.keras.models.load_model("models/lstm_model.keras")
        models["lstm_scaler"] = joblib.load("models/lstm_scaler.joblib")
    return models


def make_prediction(models: dict, df: pd.DataFrame, model_type: str) -> np.ndarray | None:
    """Generate predictions using the selected model."""
    X, y = prepare_features(df)
    available_features = list(X.columns)

    if model_type in ("Random Forest", "Both") and "rf" in models:
        X_scaled = models["rf_scaler"].transform(X)
        rf_preds = models["rf"].predict(X_scaled)
        if model_type == "Random Forest":
            return rf_preds

    if model_type in ("LSTM", "Both") and "lstm" in models:
        X_scaled = models["lstm_scaler"].transform(X)
        X_seq, _ = create_sequences(X_scaled, y.values)
        lstm_preds = models["lstm"].predict(X_seq, verbose=0).flatten()
        if model_type == "LSTM":
            return lstm_preds

    if model_type == "Both" and "rf" in models and "lstm" in models:
        # Ensemble: average of both (align lengths)
        min_len = min(len(rf_preds), len(lstm_preds))
        return (rf_preds[-min_len:] + lstm_preds[-min_len:]) / 2

    return None


def create_candlestick_chart(df: pd.DataFrame, symbol: str, predictions=None) -> go.Figure:
    """Create an interactive candlestick chart with indicators."""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=(f"{symbol} Price", "Volume", "RSI"),
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="OHLC",
    ), row=1, col=1)

    # Moving averages
    if "SMA" in show_indicators:
        if "SMA_20" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], name="SMA 20",
                                     line=dict(width=1, dash="dash")), row=1, col=1)
        if "SMA_50" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50",
                                     line=dict(width=1, dash="dash")), row=1, col=1)

    if "EMA" in show_indicators:
        if "EMA_12" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["EMA_12"], name="EMA 12",
                                     line=dict(width=1, dash="dot")), row=1, col=1)
        if "EMA_26" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["EMA_26"], name="EMA 26",
                                     line=dict(width=1, dash="dot")), row=1, col=1)

    if "Bollinger Bands" in show_indicators and "BB_Upper" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], name="BB Upper",
                                 line=dict(width=1, color="gray")), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], name="BB Lower",
                                 fill="tonexty", line=dict(width=1, color="gray")), row=1, col=1)

    # Predictions overlay
    if predictions is not None:
        pred_idx = df.index[-len(predictions):]
        fig.add_trace(go.Scatter(
            x=pred_idx, y=predictions, name="Predicted",
            line=dict(width=2, color="orange", dash="dash"),
        ), row=1, col=1)

    # Volume
    colors = ["green" if c >= o else "red" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume",
                         marker_color=colors, opacity=0.5), row=2, col=1)

    # RSI
    if "RSI" in show_indicators and "RSI" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                                 line=dict(color="purple")), row=3, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", opacity=0.5, row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.5, row=3, col=1)

    fig.update_layout(
        height=config.CHART_HEIGHT + 200,
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        margin=dict(l=50, r=50, t=50, b=30),
    )
    return fig


def create_macd_chart(df: pd.DataFrame) -> go.Figure | None:
    """Create a MACD chart."""
    if "MACD" not in df.columns:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(color="blue")))
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal", line=dict(color="orange")))
    colors = ["green" if v >= 0 else "red" for v in df["MACD_Histogram"]]
    fig.add_trace(go.Bar(x=df.index, y=df["MACD_Histogram"], name="Histogram",
                         marker_color=colors, opacity=0.6))
    fig.update_layout(height=300, template="plotly_dark", title="MACD",
                      margin=dict(l=50, r=50, t=40, b=30))
    return fig


# ── Main Dashboard ───────────────────────────────────────────────────────────

if not symbol:
    st.warning("Please enter a stock symbol.")
    st.stop()

# Price summary at the top
try:
    price_info = fetch_latest_price(symbol)
    if price_info:
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Price", f"${price_info['price']}", f"{price_info['change_pct']}%")
        col2.metric("Open", f"${price_info['open']}")
        col3.metric("High", f"${price_info['high']}")
        col4.metric("Low", f"${price_info['low']}")
        col5.metric("Volume", f"{price_info['volume']:,}")
except Exception:
    st.info("Could not fetch latest price. Continuing with historical data...")


# ── Historical Analysis Mode ─────────────────────────────────────────────────

if analysis_mode == "Historical Analysis":
    try:
        with st.spinner("Loading historical data..."):
            df = load_historical(symbol, period)

        # Load models and predict
        predictions = None
        models = load_models()
        if models:
            with st.spinner("Generating predictions..."):
                predictions = make_prediction(models, df, model_choice)

        # Main chart
        fig = create_candlestick_chart(df, symbol, predictions)
        st.plotly_chart(fig, use_container_width=True)

        # MACD chart
        if "MACD" in show_indicators:
            macd_fig = create_macd_chart(df)
            if macd_fig:
                st.plotly_chart(macd_fig, use_container_width=True)

        # Statistics
        st.subheader("Summary Statistics")
        stat_cols = st.columns(4)
        stat_cols[0].metric("Period Return",
                            f"{((df['Close'].iloc[-1] / df['Close'].iloc[0]) - 1) * 100:.2f}%")
        stat_cols[1].metric("Avg Daily Volume", f"{df['Volume'].mean():,.0f}")
        if "RSI" in df.columns:
            rsi_val = df["RSI"].iloc[-1]
            rsi_signal = "Overbought" if rsi_val > 70 else "Oversold" if rsi_val < 30 else "Neutral"
            stat_cols[2].metric("RSI", f"{rsi_val:.1f}", rsi_signal)
        if "Volatility" in df.columns:
            stat_cols[3].metric("Annualized Volatility", f"{df['Volatility'].iloc[-1]:.1f}%")

        # Model performance
        if predictions is not None and models:
            st.subheader("Model Predictions")
            pred_df = pd.DataFrame({
                "Date": df.index[-len(predictions):],
                "Actual": df["Close"].values[-len(predictions):],
                "Predicted": predictions,
            })
            pred_df["Error"] = pred_df["Actual"] - pred_df["Predicted"]
            pred_df["Error_Pct"] = (pred_df["Error"] / pred_df["Actual"]) * 100

            m1, m2, m3 = st.columns(3)
            rmse = np.sqrt(np.mean(pred_df["Error"] ** 2))
            mae = np.mean(np.abs(pred_df["Error"]))
            mape = np.mean(np.abs(pred_df["Error_Pct"]))
            m1.metric("RMSE", f"${rmse:.2f}")
            m2.metric("MAE", f"${mae:.2f}")
            m3.metric("MAPE", f"{mape:.2f}%")

            with st.expander("Prediction Details"):
                st.dataframe(pred_df.set_index("Date").tail(20).style.format({
                    "Actual": "${:.2f}", "Predicted": "${:.2f}",
                    "Error": "${:.2f}", "Error_Pct": "{:.2f}%",
                }))

        # Raw data
        with st.expander("Raw Data"):
            st.dataframe(df.tail(50))

    except Exception as e:
        st.error(f"Error loading data: {e}")


# ── Live Real-Time Mode ─────────────────────────────────────────────────────

elif analysis_mode == "Live Real-Time":
    st.subheader(f"Live Analysis: {symbol}")

    try:
        with st.spinner("Fetching live data..."):
            live_df = fetch_live_data(symbol, period="1d", interval="1m")

        if live_df.empty:
            st.warning("No live data available. Market may be closed.")
            st.stop()

        # Live price chart
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=live_df.index, y=live_df["Close"], name="Price",
            line=dict(color="cyan", width=1.5),
            fill="tozeroy", fillcolor="rgba(0,255,255,0.05)",
        ))
        fig.update_layout(
            height=400, template="plotly_dark",
            title=f"{symbol} - Live Intraday Price",
            xaxis_title="Time", yaxis_title="Price (USD)",
            margin=dict(l=50, r=50, t=50, b=30),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Intraday statistics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Current", f"${live_df['Close'].iloc[-1]:.2f}")
        day_change = live_df["Close"].iloc[-1] - live_df["Open"].iloc[0]
        day_pct = (day_change / live_df["Open"].iloc[0]) * 100
        col2.metric("Day Change", f"${day_change:.2f}", f"{day_pct:.2f}%")
        col3.metric("Day High", f"${live_df['High'].max():.2f}")
        col4.metric("Day Low", f"${live_df['Low'].min():.2f}")

        # Volume chart
        fig_vol = go.Figure()
        fig_vol.add_trace(go.Bar(
            x=live_df.index, y=live_df["Volume"], name="Volume",
            marker_color="steelblue", opacity=0.6,
        ))
        fig_vol.update_layout(
            height=200, template="plotly_dark", title="Intraday Volume",
            margin=dict(l=50, r=50, t=40, b=30),
        )
        st.plotly_chart(fig_vol, use_container_width=True)

        # Quick prediction using historical model
        models = load_models()
        if models and ("rf" in models):
            st.subheader("Real-Time Signal")
            try:
                hist_df = load_historical(symbol, "6mo")
                X, y = prepare_features(hist_df)
                X_scaled = models["rf_scaler"].transform(X)
                last_pred = models["rf"].predict(X_scaled[-1:])
                current_price = live_df["Close"].iloc[-1]
                predicted = last_pred[0]
                signal = "BUY" if predicted > current_price * 1.01 else \
                         "SELL" if predicted < current_price * 0.99 else "HOLD"
                signal_color = "green" if signal == "BUY" else "red" if signal == "SELL" else "orange"

                sc1, sc2, sc3 = st.columns(3)
                sc1.metric("Current Price", f"${current_price:.2f}")
                sc2.metric("Model Prediction", f"${predicted:.2f}")
                sc3.markdown(
                    f"<h2 style='color:{signal_color}; text-align:center'>{signal}</h2>",
                    unsafe_allow_html=True,
                )
            except Exception:
                st.info("Train models first for real-time signals.")
        else:
            st.info("No trained models found. Run training pipeline first for real-time predictions.")

        # Live data table
        with st.expander("Live Data"):
            st.dataframe(live_df.tail(30))

        # Auto-refresh
        if auto_refresh:
            import time
            time.sleep(config.DASHBOARD_REFRESH_SECONDS)
            st.rerun()

    except Exception as e:
        st.error(f"Error in live analysis: {e}")


# ── Footer ───────────────────────────────────────────────────────────────────

st.sidebar.markdown("---")
st.sidebar.markdown("**StockTrendAI v1.0**")
st.sidebar.markdown("Built with Streamlit, TensorFlow & scikit-learn")
st.sidebar.caption("Disclaimer: This is for educational purposes only. Not financial advice.")
