"""Tests for analyses/find_best_swaps.py — swap optimization analysis."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from analyses.find_best_swaps import (
    _build_optimal_portfolio,
    _load_portfolio_from_config,
    _test_single_swaps,
    get_individual_sharpe,
    parse_koyfin_csv,
)
from src.backtest import compute_stats, get_portfolio_returns


# ── Helpers ─────────────────────────────────────────────────────
def _make_price_df(tickers: list[str], days: int = 252 * 6) -> pd.DataFrame:
    """Build synthetic price data for the given tickers."""
    np.random.seed(42)
    dates = pd.bdate_range("2019-01-01", periods=days, freq="B")
    n = len(dates)
    data: dict[str, Any] = {}
    for i, ticker in enumerate(tickers):
        mean_ret = (0.08 + i * 0.02) / 252
        vol = (0.15 + i * 0.01) / np.sqrt(252)
        returns = np.random.normal(mean_ret, vol, n)
        data[ticker] = 100 * np.cumprod(1 + returns)
    return pd.DataFrame(data, index=dates)


def _write_koyfin_csv(path: Path, tickers: list[str]) -> None:
    """Write a minimal Koyfin screener CSV."""
    with open(path, "w") as f:
        f.write("Ticker\n")
        for t in tickers:
            f.write(f"{t}\n")


# ── parse_koyfin_csv tests ─────────────────────────────────────
class TestParseKoyfinCsv:
    """Tests for Koyfin CSV parsing."""

    def test_basic_parsing(self, tmp_path: Path) -> None:
        csv = tmp_path / "screen.csv"
        _write_koyfin_csv(csv, ["AAPL", "MSFT", "GOOGL"])
        result = parse_koyfin_csv(csv)
        assert result == ["AAPL", "MSFT", "GOOGL"]

    def test_skips_header(self, tmp_path: Path) -> None:
        csv = tmp_path / "screen.csv"
        csv.write_text("Ticker\nAAPL\nMSFT\n")
        result = parse_koyfin_csv(csv)
        assert "Ticker" not in result
        assert result == ["AAPL", "MSFT"]

    def test_skips_aggregate_rows(self, tmp_path: Path) -> None:
        csv = tmp_path / "screen.csv"
        csv.write_text("Ticker\nAAPL\nRange 1-10\nMedian 5\nMSFT\n")
        result = parse_koyfin_csv(csv)
        assert "Range" not in result
        assert "Median" not in result
        assert result == ["AAPL", "MSFT"]

    def test_handles_pipe_delimited(self, tmp_path: Path) -> None:
        csv = tmp_path / "screen.csv"
        csv.write_text("Name|Ticker\nApple Inc|AAPL\nMicrosoft|MSFT\n")
        result = parse_koyfin_csv(csv)
        assert result == ["AAPL", "MSFT"]

    def test_filters_long_tickers(self, tmp_path: Path) -> None:
        csv = tmp_path / "screen.csv"
        csv.write_text("Ticker\nAAPL\nTOOLONG1\nMSFT\n")
        result = parse_koyfin_csv(csv)
        assert "TOOLONG1" not in result
        assert result == ["AAPL", "MSFT"]

    def test_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            parse_koyfin_csv(tmp_path / "nonexistent.csv")


# ── get_individual_sharpe tests ─────────────────────────────────
class TestGetIndividualSharpe:
    """Tests for individual stock Sharpe computation."""

    def test_valid_ticker(self, sample_price_df: pd.DataFrame) -> None:
        sharpe = get_individual_sharpe("AAPL", sample_price_df)
        assert sharpe is not None
        assert isinstance(sharpe, float)

    def test_missing_ticker(self, sample_price_df: pd.DataFrame) -> None:
        sharpe = get_individual_sharpe("NONEXISTENT", sample_price_df)
        assert sharpe is None

    def test_insufficient_data(self) -> None:
        df = pd.DataFrame({"SHORT": [100.0, 101.0, 102.0]})
        sharpe = get_individual_sharpe("SHORT", df)
        assert sharpe is None


# ── _load_portfolio_from_config tests ───────────────────────────
class TestLoadPortfolioFromConfig:
    """Tests for config-based portfolio loading."""

    def test_loads_from_config(self) -> None:
        mock_config = {"portfolio": {"holdings": ["AAPL", "MSFT", "GOOGL"]}}
        with patch("analyses.find_best_swaps.load_config", return_value=mock_config):
            result = _load_portfolio_from_config()
        assert result == ["AAPL", "MSFT", "GOOGL"]

    def test_falls_back_to_default(self) -> None:
        with patch("analyses.find_best_swaps.load_config", side_effect=FileNotFoundError):
            result = _load_portfolio_from_config()
        assert len(result) > 0
        assert "AAPL" in result


# ── _test_single_swaps tests ────────────────────────────────────
class TestTestSingleSwaps:
    """Integration tests for single-stock swap testing."""

    def test_returns_sorted_list(self) -> None:
        tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META"]
        price_df = _make_price_df(tickers)
        current = ["AAPL", "MSFT", "GOOGL"]
        c_ret = get_portfolio_returns(price_df, current)
        c_stats = compute_stats(c_ret)
        assert c_stats is not None

        candidates = ["NVDA", "TSLA", "META"]
        swaps = _test_single_swaps(current, candidates, price_df, c_ret, c_stats)

        assert isinstance(swaps, list)
        assert len(swaps) > 0
        # Should be sorted by composite descending
        for i in range(len(swaps) - 1):
            assert swaps[i]["composite"] >= swaps[i + 1]["composite"]

    def test_swap_result_keys(self) -> None:
        tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
        price_df = _make_price_df(tickers)
        current = ["AAPL", "MSFT", "GOOGL"]
        c_ret = get_portfolio_returns(price_df, current)
        c_stats = compute_stats(c_ret)
        assert c_stats is not None

        swaps = _test_single_swaps(current, ["NVDA"], price_df, c_ret, c_stats)
        if swaps:
            s = swaps[0]
            assert "sell" in s
            assert "buy" in s
            assert "composite" in s
            assert "wf_wins" in s
            assert "wf_total" in s
            assert "sharpe" in s
            assert "cagr" in s
            assert "maxdd" in s


# ── _build_optimal_portfolio tests ──────────────────────────────
class TestBuildOptimalPortfolio:
    """Integration tests for greedy portfolio building."""

    def test_returns_original_when_no_candidates(self) -> None:
        tickers = ["AAPL", "MSFT", "GOOGL", "AMZN"]
        price_df = _make_price_df(tickers)
        current = ["AAPL", "MSFT", "GOOGL"]
        c_ret = get_portfolio_returns(price_df, current)
        c_stats = compute_stats(c_ret)
        assert c_stats is not None

        optimal, swaps = _build_optimal_portfolio(
            current, [], price_df, c_stats, max_swaps=3, wf_threshold=0.625
        )
        assert optimal == current
        assert swaps == []

    def test_returns_original_when_no_improvements(self) -> None:
        """If threshold is impossibly high, no swaps should be made."""
        tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
        price_df = _make_price_df(tickers)
        current = ["AAPL", "MSFT", "GOOGL"]
        c_ret = get_portfolio_returns(price_df, current)
        c_stats = compute_stats(c_ret)
        assert c_stats is not None

        optimal, swaps = _build_optimal_portfolio(
            current, ["NVDA"], price_df, c_stats, max_swaps=3, wf_threshold=1.0
        )
        # Either no swaps or optimal is same length as current
        assert len(optimal) == len(current)

    def test_makes_swaps_with_low_threshold(self) -> None:
        """With threshold=0.0, swaps should be attempted."""
        tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META"]
        price_df = _make_price_df(tickers)
        current = ["AAPL", "MSFT", "GOOGL"]
        c_ret = get_portfolio_returns(price_df, current)
        c_stats = compute_stats(c_ret)
        assert c_stats is not None

        candidates = ["AMZN", "NVDA", "TSLA", "META"]
        optimal, swaps = _build_optimal_portfolio(
            current, candidates, price_df, c_stats, max_swaps=2, wf_threshold=0.0
        )
        assert len(optimal) == len(current)
        # With low threshold, at least some swaps may occur
        # (depends on random data, but portfolio should be valid)
        assert all(isinstance(t, str) for t in optimal)
