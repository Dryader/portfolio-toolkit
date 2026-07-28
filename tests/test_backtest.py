"""Tests for src/backtest.py — core backtest engine."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.backtest import (
    _find_price_column,
    _load_vix,
    apply_timing,
    compute_stats,
    format_stats,
    get_portfolio_returns,
    get_timing_mask,
    load_prices,
    run_backtest,
)


class TestFindPriceColumn:
    """Tests for _find_price_column helper."""

    def test_exact_match(self):
        df = pd.DataFrame({"adjusted_close": [1, 2], "open": [3, 4]})
        assert _find_price_column(df) == "adjusted_close"

    def test_fuzzy_match(self):
        df = pd.DataFrame({"Adjusted Close": [1, 2], "open": [3, 4]})
        assert _find_price_column(df) == "Adjusted Close"

    def test_fallback_to_first(self):
        df = pd.DataFrame({"close": [1, 2], "open": [3, 4]})
        assert _find_price_column(df) == "close"

    def test_empty_df(self):
        df = pd.DataFrame()
        assert _find_price_column(df) is None


class TestGetPortfolioReturns:
    """Tests for get_portfolio_returns."""

    def test_basic_returns(self, sample_price_df):
        returns = get_portfolio_returns(sample_price_df, ["AAPL", "MSFT", "GOOGL"])
        assert isinstance(returns, pd.Series)
        assert len(returns) > 0

    def test_missing_tickers_warning(self, sample_price_df):
        returns = get_portfolio_returns(sample_price_df, ["AAPL", "MSFT", "GOOGL", "MISSING"])
        assert len(returns) > 0

    def test_too_few_stocks_raises(self, sample_price_df):
        with pytest.raises(ValueError, match="at least 3"):
            get_portfolio_returns(sample_price_df, ["AAPL", "MSFT"])

    def test_all_missing_raises(self, sample_price_df):
        with pytest.raises(ValueError, match="at least 3"):
            get_portfolio_returns(sample_price_df, ["FAKE1", "FAKE2", "FAKE3"])


class TestComputeStats:
    """Tests for compute_stats."""

    def test_valid_returns(self, sample_returns):
        stats = compute_stats(sample_returns)
        assert stats is not None
        assert "sharpe" in stats
        assert "sortino" in stats
        assert "calmar" in stats
        assert "cagr" in stats
        assert "vol" in stats
        assert "maxdd" in stats
        assert "yearly" in stats

    def test_insufficient_data_returns_none(self):
        short_returns = pd.Series(np.random.normal(0, 0.01, 100))
        assert compute_stats(short_returns) is None

    def test_zero_vol(self):
        dates = pd.bdate_range("2020-01-01", periods=300)
        returns = pd.Series(np.zeros(300), index=dates)
        stats = compute_stats(returns)
        assert stats is not None
        assert stats["sharpe"] == 0.0

    def test_maxdd_is_negative(self, sample_returns):
        stats = compute_stats(sample_returns)
        assert stats["maxdd"] <= 0


class TestFormatStats:
    """Tests for format_stats."""

    def test_valid_stats(self, sample_returns):
        stats = compute_stats(sample_returns)
        result = format_stats(stats)
        assert "Sharpe=" in result
        assert "CAGR=" in result

    def test_none_stats(self):
        result = format_stats(None)
        assert "Insufficient" in result


class TestGetTimingMask:
    """Tests for get_timing_mask."""

    def test_basic_mask(self, sample_price_df):
        mask = get_timing_mask(sample_price_df)
        assert isinstance(mask, pd.Series)
        assert mask.dtype == bool
        assert len(mask) > 0

    def test_missing_spy_raises(self):
        df = pd.DataFrame({"AAPL": [100, 101, 102]})
        with pytest.raises(ValueError, match="SPY not in price data"):
            get_timing_mask(df)


class TestApplyTiming:
    """Tests for apply_timing."""

    def test_timing_with_bil(self, sample_price_df):
        returns = get_portfolio_returns(sample_price_df, ["AAPL", "MSFT", "GOOGL"])
        mask = get_timing_mask(sample_price_df)
        result = apply_timing(returns, mask, sample_price_df)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_timing_without_bil(self, sample_price_df):
        returns = get_portfolio_returns(sample_price_df, ["AAPL", "MSFT", "GOOGL"])
        mask = get_timing_mask(sample_price_df)
        df_no_bil = sample_price_df.drop(columns=["BIL"])
        result = apply_timing(returns, mask, df_no_bil)
        assert isinstance(result, pd.Series)
        assert len(result) > 0


def _write_price_csv(path: Path, ticker: str, n_days: int = 600, trend: float = 0.10) -> None:
    """Write a synthetic EODHD-style price CSV."""
    dates = pd.bdate_range("2020-01-01", periods=n_days, freq="B")
    daily_ret = trend / 252
    prices = 100 * np.cumprod(np.ones(n_days) + daily_ret)
    df = pd.DataFrame({"adjusted_close": prices}, index=dates)
    df.index.name = "date"
    df.to_csv(path)


class TestLoadPrices:
    """Tests for load_prices with real CSV files."""

    def test_loads_valid_csvs(self, tmp_path: Path) -> None:
        _write_price_csv(tmp_path / "AAPL.csv", "AAPL", n_days=700)
        _write_price_csv(tmp_path / "MSFT.csv", "MSFT", n_days=700)
        _write_price_csv(tmp_path / "GOOGL.csv", "GOOGL", n_days=700)
        price_df, rejected = load_prices(str(tmp_path), filter_penny=False, filter_delisted=False)
        assert len(price_df.columns) == 3
        assert "AAPL" in price_df.columns

    def test_filters_short_data(self, tmp_path: Path) -> None:
        _write_price_csv(tmp_path / "SHORT.csv", "SHORT", n_days=100)
        _write_price_csv(tmp_path / "AAPL.csv", "AAPL", n_days=700)
        price_df, _ = load_prices(str(tmp_path), filter_penny=False, filter_delisted=False)
        assert "SHORT" not in price_df.columns

    def test_filters_penny_stocks(self, tmp_path: Path) -> None:
        dates = pd.bdate_range("2020-01-01", periods=700, freq="B")
        df = pd.DataFrame({"adjusted_close": np.ones(700) * 0.50}, index=dates)
        df.index.name = "date"
        df.to_csv(tmp_path / "PENNY.csv")
        _write_price_csv(tmp_path / "AAPL.csv", "AAPL", n_days=700)
        price_df, rejected = load_prices(str(tmp_path), filter_penny=True, filter_delisted=False)
        assert "PENNY" not in price_df.columns
        assert any(r[0] == "PENNY" and r[1] == "penny" for r in rejected)

    def test_missing_dir_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_prices(str(tmp_path / "nonexistent"))

    def test_handles_corrupt_csv(self, tmp_path: Path) -> None:
        (tmp_path / "CORRUPT.csv").write_text("not,csv\ndata,here,extra")
        _write_price_csv(tmp_path / "AAPL.csv", "AAPL", n_days=700)
        price_df, _ = load_prices(str(tmp_path), filter_penny=False, filter_delisted=False)
        assert "CORRUPT" not in price_df.columns


class TestLoadVix:
    """Tests for _load_vix helper."""

    def test_loads_from_cache(self, tmp_path: Path) -> None:
        dates = pd.bdate_range("2020-01-01", periods=700, freq="B")
        vix_df = pd.DataFrame({"adjusted_close": np.ones(700) * 15.0}, index=dates)
        vix_df.index.name = "date"
        vix_df.to_csv(tmp_path / "VIX.INDX.csv")
        spy = pd.Series(np.ones(700) * 400, index=dates)
        with patch("src.backtest.get_cache_dir", return_value=str(tmp_path)):
            vix = _load_vix(spy)
        assert len(vix) == 700


class TestRunBacktest:
    """Integration test for run_backtest."""

    def test_runs_without_timing(self, tmp_path: Path) -> None:
        for t in ["AAPL", "MSFT", "GOOGL"]:
            _write_price_csv(tmp_path / f"{t}.csv", t, n_days=1600)
        with patch("src.backtest.get_cache_dir", return_value=str(tmp_path)):
            stats = run_backtest(
                ["AAPL", "MSFT", "GOOGL"], use_timing=False, cache_dir=str(tmp_path)
            )
        assert stats is not None
        assert "sharpe" in stats
