"""
StockTrendAI - Machine Learning Models Module
Implements LSTM and Random Forest models for stock price prediction.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os
import config

# Lazy import TensorFlow to avoid slow startup when not needed
_tf = None
_keras = None


def _import_tf():
    global _tf, _keras
    if _tf is None:
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
        import tensorflow as tf
        _tf = tf
        _keras = tf.keras
    return _tf, _keras


# ── LSTM Model ──────────────────────────────────────────────────────────────

def build_lstm_model(input_shape: tuple) -> object:
    """Build an LSTM neural network model."""
    tf, keras = _import_tf()

    model = keras.Sequential([
        keras.layers.LSTM(config.LSTM_UNITS[0], return_sequences=True, input_shape=input_shape),
        keras.layers.Dropout(config.LSTM_DROPOUT),
        keras.layers.LSTM(config.LSTM_UNITS[1], return_sequences=False),
        keras.layers.Dropout(config.LSTM_DROPOUT),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1),
    ])

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse", metrics=["mae"])
    return model


def train_lstm(X_train: np.ndarray, y_train: np.ndarray,
               X_val: np.ndarray = None, y_val: np.ndarray = None,
               epochs: int = None, batch_size: int = None) -> tuple:
    """Train the LSTM model and return model + training history."""
    tf, keras = _import_tf()

    epochs = epochs or config.LSTM_EPOCHS
    batch_size = batch_size or config.LSTM_BATCH_SIZE

    model = build_lstm_model((X_train.shape[1], X_train.shape[2]))

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
    ]

    validation_data = (X_val, y_val) if X_val is not None else None

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=validation_data,
        callbacks=callbacks,
        verbose=1,
    )

    return model, history


def predict_lstm(model, X: np.ndarray) -> np.ndarray:
    """Make predictions using the trained LSTM model."""
    return model.predict(X, verbose=0).flatten()


def save_lstm_model(model, path: str = "models/lstm_model.keras"):
    """Save the LSTM model to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model.save(path)
    print(f"LSTM model saved to {path}")


def load_lstm_model(path: str = "models/lstm_model.keras"):
    """Load a saved LSTM model."""
    _, keras = _import_tf()
    return keras.models.load_model(path)


# ── Random Forest Model ─────────────────────────────────────────────────────

def build_random_forest() -> RandomForestRegressor:
    """Build a Random Forest regressor model."""
    return RandomForestRegressor(
        n_estimators=config.RF_N_ESTIMATORS,
        max_depth=config.RF_MAX_DEPTH,
        random_state=config.RF_RANDOM_STATE,
        n_jobs=-1,
    )


def train_random_forest(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestRegressor:
    """Train the Random Forest model."""
    model = build_random_forest()
    model.fit(X_train, y_train)
    return model


def predict_rf(model: RandomForestRegressor, X: np.ndarray) -> np.ndarray:
    """Make predictions using the trained Random Forest model."""
    return model.predict(X)


def get_feature_importance(model: RandomForestRegressor, feature_names: list[str]) -> pd.DataFrame:
    """Get feature importance from the Random Forest model."""
    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    return importance


def save_rf_model(model: RandomForestRegressor, path: str = "models/rf_model.joblib"):
    """Save the Random Forest model to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"Random Forest model saved to {path}")


def load_rf_model(path: str = "models/rf_model.joblib") -> RandomForestRegressor:
    """Load a saved Random Forest model."""
    return joblib.load(path)


# ── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Evaluate model performance with multiple metrics."""
    return {
        "rmse": round(np.sqrt(mean_squared_error(y_true, y_pred)), 4),
        "mae": round(mean_absolute_error(y_true, y_pred), 4),
        "r2": round(r2_score(y_true, y_pred), 4),
        "mape": round(np.mean(np.abs((y_true - y_pred) / y_true)) * 100, 4),
    }


def compare_models(results: dict[str, dict]) -> pd.DataFrame:
    """Compare multiple model results side by side."""
    return pd.DataFrame(results).T


# ── Training Pipeline ────────────────────────────────────────────────────────

def train_pipeline(df: pd.DataFrame, feature_cols: list[str] = None) -> dict:
    """
    Full training pipeline: prepares data, trains both models, and returns results.
    """
    from data_preprocessor import prepare_features, scale_data, create_sequences

    feature_cols = feature_cols or config.FEATURE_COLUMNS
    X, y = prepare_features(df, feature_cols)
    available_features = list(X.columns)

    # Split data
    split_idx = int(len(X) * (1 - config.TEST_SIZE))
    X_train_raw, X_test_raw = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train_raw, y_test_raw = y.iloc[:split_idx], y.iloc[split_idx:]

    results = {}

    # ── Train Random Forest ──
    print("\n Training Random Forest...")
    X_train_scaled, scaler = scale_data(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    rf_model = train_random_forest(X_train_scaled, y_train_raw.values)
    rf_preds = predict_rf(rf_model, X_test_scaled)
    rf_metrics = evaluate_model(y_test_raw.values, rf_preds)
    print(f"  RF Metrics: {rf_metrics}")

    results["random_forest"] = {
        "model": rf_model,
        "scaler": scaler,
        "predictions": rf_preds,
        "metrics": rf_metrics,
        "feature_importance": get_feature_importance(rf_model, available_features),
    }

    # ── Train LSTM ──
    print("\n Training LSTM...")
    X_all_scaled, lstm_scaler = scale_data(X)
    y_all = y.values

    X_seq, y_seq = create_sequences(X_all_scaled, y_all)
    seq_split = int(len(X_seq) * (1 - config.TEST_SIZE))
    val_split = int(seq_split * (1 - config.VALIDATION_SIZE))

    X_train_seq = X_seq[:val_split]
    y_train_seq = y_seq[:val_split]
    X_val_seq = X_seq[val_split:seq_split]
    y_val_seq = y_seq[val_split:seq_split]
    X_test_seq = X_seq[seq_split:]
    y_test_seq = y_seq[seq_split:]

    lstm_model, history = train_lstm(X_train_seq, y_train_seq, X_val_seq, y_val_seq)
    lstm_preds = predict_lstm(lstm_model, X_test_seq)
    lstm_metrics = evaluate_model(y_test_seq, lstm_preds)
    print(f"  LSTM Metrics: {lstm_metrics}")

    results["lstm"] = {
        "model": lstm_model,
        "scaler": lstm_scaler,
        "predictions": lstm_preds,
        "metrics": lstm_metrics,
        "history": history,
    }

    # ── Save models ──
    save_rf_model(rf_model)
    save_lstm_model(lstm_model)
    joblib.dump(scaler, "models/rf_scaler.joblib")
    joblib.dump(lstm_scaler, "models/lstm_scaler.joblib")

    # ── Comparison ──
    comparison = compare_models({
        "Random Forest": rf_metrics,
        "LSTM": lstm_metrics,
    })
    print("\n Model Comparison:")
    print(comparison)

    results["comparison"] = comparison
    results["test_dates"] = df.index[split_idx:]
    results["y_test"] = y_test_raw.values

    return results


if __name__ == "__main__":
    from data_collector import fetch_historical_data
    from data_preprocessor import add_all_indicators

    df = fetch_historical_data("AAPL")
    df = add_all_indicators(df)
    results = train_pipeline(df)
