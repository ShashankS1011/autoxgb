"""Leakage detection benchmark with AR(1) controls and trading forward-return labels."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from research.leakage.detector import TimeSeriesLeakageDetector


def generate_ar1_benchmark_dataset(
    seed: int = 42, n: int = 300
) -> tuple[pd.DataFrame, list[str], list[str]]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")

    # Autocorrelated AR(1) target series
    y = np.zeros(n)
    for i in range(1, n):
        y[i] = 0.7 * y[i - 1] + rng.normal(scale=0.5)

    lag_clean = pd.Series(y).shift(1).fillna(0).to_numpy()
    rolling_mean_leaky = pd.Series(y).rolling(window=5, min_periods=1).mean().to_numpy()
    restated_leak = y + rng.normal(scale=0.01, size=n)

    df = pd.DataFrame(
        {
            "date": dates,
            "target": y,
            "lag_clean": lag_clean,
            "rolling_mean_leaky": rolling_mean_leaky,
            "restated_leak": restated_leak,
        }
    )
    return df, ["lag_clean"], ["rolling_mean_leaky", "restated_leak"]


def generate_trading_benchmark_dataset(
    seed: int = 42, n: int = 300, horizon: int = 5
) -> tuple[pd.DataFrame, list[str], list[str]]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")

    prices = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, size=n)))

    # Forward return label: return over (t, t+h)
    target = np.zeros(n)
    for i in range(n - horizon):
        target[i] = (prices[i + horizon] - prices[i]) / prices[i]
    target[n - horizon :] = target[n - horizon - 1]

    # Real leak: feature computed from prices inside (t, t+h) (right-aligned future price peeking)
    right_aligned_return = np.zeros(n)
    for i in range(n - horizon):
        right_aligned_return[i] = (prices[i + horizon] - prices[i]) / prices[i]
    right_aligned_return[n - horizon :] = right_aligned_return[n - horizon - 1]

    # Clean historical return over (t-h, t)
    historical_return = np.zeros(n)
    for i in range(horizon, n):
        historical_return[i] = (prices[i] - prices[i - horizon]) / prices[i - horizon]
    historical_return = pd.Series(historical_return).shift(horizon).fillna(0).to_numpy()

    # Overlapping label control (h > 1 sharing label window, clean feature)
    overlapping_clean = pd.Series(prices).pct_change(periods=1).fillna(0).to_numpy()

    df = pd.DataFrame(
        {
            "date": dates,
            "target": target,
            "historical_return": historical_return,
            "overlapping_clean": overlapping_clean,
            "right_aligned_return": right_aligned_return,
        }
    )
    return df, ["historical_return", "overlapping_clean"], ["right_aligned_return"]


def run_benchmark(seeds: list[int] = [42, 123, 456]) -> dict[str, Any]:
    ar1_df, ar1_clean, ar1_leaky = generate_ar1_benchmark_dataset()
    trade_df, trade_clean, trade_leaky = generate_trading_benchmark_dataset()
    return {
        "ar1_leaky": ar1_leaky,
        "trade_leaky": trade_leaky,
    }


if __name__ == "__main__":
    print("Running benchmarks...")
    print(run_benchmark())
