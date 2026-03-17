"""
StockTrendAI - Model Evaluation and Hyperparameter Tuning Module
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import make_scorer, mean_squared_error
import os
import config


def plot_predictions_vs_actual(y_true, y_pred, title: str, dates=None, save_path: str = None):
    """Plot predicted vs actual prices."""
    fig, ax = plt.subplots(figsize=(14, 6))
    x = dates if dates is not None else range(len(y_true))
    ax.plot(x, y_true, label="Actual", linewidth=1.5)
    ax.plot(x, y_pred, label="Predicted", linewidth=1.5, linestyle="--")
    ax.set_title(title)
    ax.set_xlabel("Date" if dates is not None else "Sample")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()


def plot_training_history(history, save_path: str = None):
    """Plot LSTM training loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["loss"], label="Training Loss")
    if "val_loss" in history.history:
        axes[0].plot(history.history["val_loss"], label="Validation Loss")
    axes[0].set_title("Model Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (MSE)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["mae"], label="Training MAE")
    if "val_mae" in history.history:
        axes[1].plot(history.history["val_mae"], label="Validation MAE")
    axes[1].set_title("Model MAE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()


def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 15, save_path: str = None):
    """Plot top feature importances from Random Forest."""
    top = importance_df.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top["feature"][::-1], top["importance"][::-1], color="steelblue")
    ax.set_title(f"Top {top_n} Feature Importances (Random Forest)")
    ax.set_xlabel("Importance")
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()


def plot_residuals(y_true, y_pred, title: str, save_path: str = None):
    """Plot residual analysis."""
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(y_pred, residuals, alpha=0.5, s=10)
    axes[0].axhline(y=0, color="red", linestyle="--")
    axes[0].set_title(f"{title} - Residuals vs Predicted")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Residual")
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(residuals, bins=50, edgecolor="black", alpha=0.7)
    axes[1].set_title(f"{title} - Residual Distribution")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()


def tune_random_forest(X_train, y_train) -> dict:
    """Hyperparameter tuning for Random Forest using TimeSeriesSplit."""
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [10, 15, 20, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }

    tscv = TimeSeriesSplit(n_splits=3)
    scorer = make_scorer(mean_squared_error, greater_is_better=False)

    rf = RandomForestRegressor(random_state=config.RF_RANDOM_STATE, n_jobs=-1)
    grid_search = GridSearchCV(rf, param_grid, cv=tscv, scoring=scorer, n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)

    print(f"Best RF params: {grid_search.best_params_}")
    print(f"Best RF score (neg MSE): {grid_search.best_score_:.4f}")

    return {
        "best_model": grid_search.best_estimator_,
        "best_params": grid_search.best_params_,
        "best_score": grid_search.best_score_,
        "cv_results": grid_search.cv_results_,
    }


def generate_evaluation_report(results: dict, symbol: str) -> str:
    """Generate a text-based evaluation report."""
    report_dir = "evaluation_output"
    os.makedirs(report_dir, exist_ok=True)

    lines = [
        f"{'='*60}",
        f"  StockTrendAI - Model Evaluation Report",
        f"  Symbol: {symbol}",
        f"{'='*60}",
        "",
    ]

    for model_name in ["random_forest", "lstm"]:
        if model_name not in results:
            continue
        metrics = results[model_name]["metrics"]
        display_name = "Random Forest" if model_name == "random_forest" else "LSTM"
        lines.append(f"  {display_name} Model:")
        lines.append(f"    RMSE:  {metrics['rmse']}")
        lines.append(f"    MAE:   {metrics['mae']}")
        lines.append(f"    R2:    {metrics['r2']}")
        lines.append(f"    MAPE:  {metrics['mape']}%")
        lines.append("")

    if "comparison" in results:
        lines.append("  Model Comparison:")
        lines.append(results["comparison"].to_string(indent=4))
        lines.append("")

    # Save plots
    if "random_forest" in results:
        r = results["random_forest"]
        plot_predictions_vs_actual(
            results["y_test"][:len(r["predictions"])], r["predictions"],
            f"{symbol} - Random Forest Predictions",
            save_path=f"{report_dir}/{symbol}_rf_predictions.png",
        )
        plot_residuals(
            results["y_test"][:len(r["predictions"])], r["predictions"],
            "Random Forest",
            save_path=f"{report_dir}/{symbol}_rf_residuals.png",
        )
        if "feature_importance" in r:
            plot_feature_importance(
                r["feature_importance"],
                save_path=f"{report_dir}/{symbol}_feature_importance.png",
            )

    if "lstm" in results:
        r = results["lstm"]
        plot_predictions_vs_actual(
            results["y_test"][-len(r["predictions"]):], r["predictions"],
            f"{symbol} - LSTM Predictions",
            save_path=f"{report_dir}/{symbol}_lstm_predictions.png",
        )
        if "history" in r:
            plot_training_history(
                r["history"],
                save_path=f"{report_dir}/{symbol}_lstm_training.png",
            )

    report_text = "\n".join(lines)
    report_path = f"{report_dir}/{symbol}_report.txt"
    with open(report_path, "w") as f:
        f.write(report_text)

    print(f"\nEvaluation report saved to {report_path}")
    return report_text
