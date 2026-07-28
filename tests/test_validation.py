"""Tests for src/validation.py — validation framework."""

import numpy as np
import pandas as pd
import pytest

from src.validation import (
    bootstrap_sharpe,
    multiple_testing_correction,
    paired_t_test,
    scorecard_checks,
    walk_forward_annual,
    walk_forward_monthly,
)


@pytest.fixture
def two_return_series():
    """Two synthetic return series where 'new' slightly outperforms 'current'."""
    np.random.seed(42)
    dates = pd.bdate_range("2019-01-01", periods=252 * 7, freq="B")

    daily_mean_c = 0.08 / 252
    daily_std = 0.18 / np.sqrt(252)
    current = pd.Series(np.random.normal(daily_mean_c, daily_std, len(dates)), index=dates)

    daily_mean_n = 0.12 / 252
    new = pd.Series(np.random.normal(daily_mean_n, daily_std, len(dates)), index=dates)

    return current, new


class TestWalkForwardAnnual:
    """Tests for walk_forward_annual."""

    def test_returns_tuple(self, two_return_series):
        current, new = two_return_series
        wins, total, details = walk_forward_annual(current, new)
        assert isinstance(wins, int)
        assert isinstance(total, int)
        assert isinstance(details, list)
        assert wins <= total

    def test_custom_years(self, two_return_series):
        current, new = two_return_series
        wins, total, details = walk_forward_annual(current, new, years=range(2020, 2024))
        assert total >= 0

    def test_details_format(self, two_return_series):
        current, new = two_return_series
        _, _, details = walk_forward_annual(current, new)
        for year, c_sh, n_sh, winner in details:
            assert isinstance(year, int)
            assert isinstance(c_sh, float)
            assert isinstance(n_sh, float)
            assert winner in ("NEW", "CURRENT")


class TestWalkForwardMonthly:
    """Tests for walk_forward_monthly."""

    def test_returns_tuple(self, two_return_series):
        current, new = two_return_series
        wins, total = walk_forward_monthly(current, new)
        assert isinstance(wins, int)
        assert isinstance(total, int)
        assert wins <= total


class TestBootstrapSharpe:
    """Tests for bootstrap_sharpe."""

    def test_returns_tuple(self, two_return_series):
        current, new = two_return_series
        p_better, median_diff, diffs = bootstrap_sharpe(current, new, n_resamples=100)
        assert 0 <= p_better <= 1
        assert isinstance(median_diff, float)
        assert isinstance(diffs, np.ndarray)
        assert len(diffs) == 100

    def test_reproducible(self, two_return_series):
        current, new = two_return_series
        r1 = bootstrap_sharpe(current, new, n_resamples=50, seed=42)
        r2 = bootstrap_sharpe(current, new, n_resamples=50, seed=42)
        assert r1[0] == r2[0]


class TestPairedTTest:
    """Tests for paired_t_test."""

    def test_returns_tuple(self, two_return_series):
        current, new = two_return_series
        result = paired_t_test(current, new)
        assert len(result) == 3
        t, p, diff = result
        if t is not None:
            assert isinstance(t, float)
            assert isinstance(p, float)
            assert isinstance(diff, np.ndarray)

    def test_insufficient_data(self):
        dates = pd.bdate_range("2025-01-01", periods=10)
        short = pd.Series(np.random.normal(0, 0.01, 10), index=dates)
        t, p, diff = paired_t_test(short, short)
        assert t is None


class TestMultipleTestingCorrection:
    """Tests for multiple_testing_correction."""

    def test_basic(self):
        result = multiple_testing_correction(n_tests=10, walk_forward_wins=7, walk_forward_total=8)
        assert "wf_p" in result
        assert "bonferroni_p" in result
        assert "p_chance" in result
        assert "needed_wins" in result
        assert result["bonferroni_p"] <= 1.0

    def test_many_tests_inflates_p(self):
        few = multiple_testing_correction(2, 6, 8)
        many = multiple_testing_correction(100, 6, 8)
        assert many["bonferroni_p"] >= few["bonferroni_p"]


class TestScorecardChecks:
    """Tests for scorecard_checks."""

    def test_basic(self, sample_price_df):
        current_stats = {
            "sharpe": 1.0,
            "sortino": 1.2,
            "calmar": 0.8,
            "cagr": 0.10,
            "vol": 0.15,
            "maxdd": -0.20,
        }
        new_stats = {
            "sharpe": 1.5,
            "sortino": 1.8,
            "calmar": 1.2,
            "cagr": 0.15,
            "vol": 0.14,
            "maxdd": -0.15,
        }
        checks, passed = scorecard_checks(
            current_stats,
            new_stats,
            walk_forward_wins=7,
            walk_forward_total=8,
            swapped_in_tickers=["AAPL", "MSFT"],
            price_df=sample_price_df,
            all_swaps_individually_better=True,
        )
        assert isinstance(checks, dict)
        assert isinstance(passed, int)
        assert passed >= 0
        assert "Sharpe improvement" in checks
        assert checks["Sharpe improvement"] is True
