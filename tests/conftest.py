"""Pytest configuration and shared fixtures."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure src is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def sample_returns() -> pd.Series:
    """Generate synthetic daily returns for testing (5 years of data)."""
    np.random.seed(42)
    dates = pd.bdate_range("2020-01-01", periods=252 * 5, freq="B")
    # ~10% annual return, ~18% vol
    daily_mean = 0.10 / 252
    daily_std = 0.18 / np.sqrt(252)
    returns = np.random.normal(daily_mean, daily_std, len(dates))
    return pd.Series(returns, index=dates)


@pytest.fixture
def sample_price_df() -> pd.DataFrame:
    """Generate a synthetic price DataFrame with SPY and a few stocks."""
    np.random.seed(42)
    dates = pd.bdate_range("2020-01-01", periods=252 * 5, freq="B")
    n = len(dates)

    def _make_price(mean_ret: float = 0.10, vol: float = 0.18) -> pd.Series:
        daily_mean = mean_ret / 252
        daily_std = vol / np.sqrt(252)
        returns = np.random.normal(daily_mean, daily_std, n)
        prices = 100 * np.cumprod(1 + returns)
        return pd.Series(prices, index=dates)

    return pd.DataFrame(
        {
            "SPY": _make_price(0.10, 0.15),
            "AAPL": _make_price(0.15, 0.25),
            "MSFT": _make_price(0.12, 0.20),
            "GOOGL": _make_price(0.11, 0.22),
            "BIL": _make_price(0.02, 0.01),
            "AMZN": _make_price(0.13, 0.28),
        }
    )


@pytest.fixture
def sample_config() -> dict:
    """Sample portfolio configuration dict."""
    return {
        "portfolio": {
            "name": "Test Portfolio",
            "holdings": ["AAPL", "MSFT", "GOOGL"],
        },
        "timing_model": {
            "exit_conditions": ["SPY < 200-day SMA", "VIX > 20"],
            "reentry_condition": "SPY > 200-day SMA OR VIX < 20",
            "cash_holding": "BIL",
        },
        "rebalancing": {
            "frequency": "quarterly",
            "weight": "equal",
        },
        "backtest": {
            "start_date": "2016-01-01",
        },
        "data": {
            "price_source": "eodhd",
            "cache_directory": "~/.hermes/cache/eodhd_prices",
        },
    }
