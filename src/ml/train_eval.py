"""Train and compare ML evaluation models (Linear/Ridge, RF, HGB, MLP).

Uses ``GroupShuffleSplit`` grouped by ``episode_id`` to guarantee zero data
leakage between training and test states.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.agents.heuristics import FEATURE_NAMES


def _evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    t0 = time.perf_counter()
    preds = model.predict(X_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    preds_clipped = np.clip(preds, -1.0, 1.0)

    mae = float(mean_absolute_error(y_test, preds_clipped))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds_clipped)))
    r2 = float(r2_score(y_test, preds_clipped))

    # Sign accuracy on decisive (non-draw) test states
    mask = y_test != 0
    if np.any(mask):
        sign_acc = float(np.mean(np.sign(preds_clipped[mask]) == np.sign(y_test[mask])))
    else:
        sign_acc = 0.0

    ms_per_1k = elapsed_ms / max(1e-9, len(X_test) / 1000.0)
    return {
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
        "r2": round(r2, 5),
        "sign_accuracy": round(sign_acc, 5),
        "infer_ms_per_1k": round(ms_per_1k, 4),
    }


def _plot_model_comparison(metrics: dict[str, dict[str, float]], out_path: str) -> None:
    names = list(metrics.keys())
    rmse_vals = [metrics[k]["rmse"] for k in names]
    r2_vals = [metrics[k]["r2"] for k in names]
    acc_vals = [metrics[k]["sign_accuracy"] for k in names]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    colors = ["#4C78A8", "#54A24B", "#F58518", "#B279A2"]

    axes[0].bar(names, rmse_vals, color=colors[: len(names)])
    axes[0].set_title("RMSE (lower is better)")
    axes[0].set_ylabel("RMSE")
    axes[0].tick_params(axis="x", rotation=20)
    for i, v in enumerate(rmse_vals):
        axes[0].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)

    axes[1].bar(names, r2_vals, color=colors[: len(names)])
    axes[1].set_title("R² Score (higher is better)")
    axes[1].set_ylabel("R²")
    axes[1].set_ylim(0, max(0.2, max(r2_vals) * 1.25))
    axes[1].tick_params(axis="x", rotation=20)
    for i, v in enumerate(r2_vals):
        axes[1].text(i, max(v, 0) + 0.015, f"{v:.3f}", ha="center", fontsize=9)

    axes[2].bar(names, acc_vals, color=colors[: len(names)])
    axes[2].set_title("Outcome Sign Accuracy")
    axes[2].set_ylabel("Accuracy")
    axes[2].set_ylim(0.5, 1.0)
    axes[2].tick_params(axis="x", rotation=20)
    for i, v in enumerate(acc_vals):
        axes[2].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)

    fig.suptitle("ML Evaluation Model Comparison (Episode-Grouped Test Split)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_ridge_weights(ridge_pipeline: Pipeline, out_path: str) -> dict[str, float]:
    coefs = ridge_pipeline.named_steps["ridge"].coef_
    pairs = sorted(zip(FEATURE_NAMES, coefs), key=lambda kv: abs(kv[1]), reverse=True)
    labels = [p[0] for p in pairs][::-1]
    vals = [float(p[1]) for p in pairs][::-1]
    bar_colors = ["#2A9D8F" if v >= 0 else "#E76F51" for v in vals]

    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    ax.barh(labels, vals, color=bar_colors)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_title("Standardized Ridge Regression Coefficients (Linear Eval)")
    ax.set_xlabel("Weight (impact on predicted outcome)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return {k: round(float(v), 5) for k, v in pairs}


def _plot_calibration(
    y_test: np.ndarray,
    preds_map: dict[str, np.ndarray],
    out_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    bins = np.linspace(-1.0, 1.0, 11)
    ax.plot([-1, 1], [-1, 1], "--", color="#666666", label="Ideal calibration")
    for name, preds in preds_map.items():
        clipped = np.clip(preds, -1.0, 1.0)
        xs, ys = [], []
        for i in range(len(bins) - 1):
            mask = (clipped >= bins[i]) & (clipped < bins[i + 1])
            if np.sum(mask) >= 15:
                xs.append(float(np.mean(clipped[mask])))
                ys.append(float(np.mean(y_test[mask])))
        if xs:
            ax.plot(xs, ys, marker="o", label=name)
    ax.set_xlabel("Predicted value bin mean")
    ax.set_ylabel("Empirical mean outcome")
    ax.set_title("Value Function Calibration Curve (Test Set)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(
    df: pd.DataFrame,
    models_dir: str = "models",
    results_dir: str = "results",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train Ridge, RandomForest, HistGradientBoosting, and MLP models."""
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    X = df[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y = df["outcome"].to_numpy(dtype=np.float32)
    groups = df["episode_id"].to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    models: dict[str, Any] = {
        "Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=10.0)),
        ]),
        "RandomForest": RandomForestRegressor(
            n_estimators=120,
            max_depth=12,
            min_samples_leaf=8,
            random_state=random_state,
            n_jobs=-1,
        ),
        "HistGBR": HistGradientBoostingRegressor(
            max_iter=200,
            max_depth=6,
            learning_rate=0.06,
            l2_regularization=1.0,
            random_state=random_state,
        ),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=0.01,
                batch_size=256,
                max_iter=60,
                early_stopping=True,
                n_iter_no_change=8,
                random_state=random_state,
            )),
        ]),
    }

    metrics: dict[str, dict[str, float]] = {}
    train_times: dict[str, float] = {}
    preds_map: dict[str, np.ndarray] = {}

    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_times[name] = round(time.perf_counter() - t0, 3)
        metrics[name] = _evaluate_model(model, X_test, y_test)
        metrics[name]["train_time_s"] = train_times[name]
        preds_map[name] = model.predict(X_test)
        joblib.dump(model, os.path.join(models_dir, f"{name.lower()}_eval.joblib"))

    # Select best model by lowest RMSE
    best_name = min(metrics.keys(), key=lambda k: metrics[k]["rmse"])
    joblib.dump(models[best_name], os.path.join(models_dir, "best_eval_model.joblib"))

    # Save plots
    _plot_model_comparison(metrics, os.path.join(results_dir, "ml_model_comparison.png"))
    ridge_weights = _plot_ridge_weights(models["Ridge"], os.path.join(results_dir, "ml_feature_weights.png"))
    _plot_calibration(y_test, preds_map, os.path.join(results_dir, "ml_calibration.png"))

    summary = {
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(train_idx)),
            "test_rows": int(len(test_idx)),
            "num_episodes": int(df["episode_id"].nunique()),
            "matchup_counts": {k: int(v) for k, v in df.groupby("episode_id")["matchup"].first().value_counts().items()},
            "outcome_mean": round(float(np.mean(y)), 5),
        },
        "best_model": best_name,
        "models": metrics,
        "ridge_standardized_weights": ridge_weights,
        "feature_names": FEATURE_NAMES,
    }
    with open(os.path.join(models_dir, "ml_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
