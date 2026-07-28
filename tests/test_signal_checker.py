"""Tests for tools/signal_checker.py — daily market timing signal."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from tools.signal_checker import (
    _download_with_retry,
    get_signal,
    load_last_state,
    main,
    save_state,
)


# ── Helpers ─────────────────────────────────────────────────────
def _make_spy_df(days: int = 250, trend: float = 0.10) -> pd.DataFrame:
    """Build a synthetic SPY history DataFrame."""
    dates = pd.bdate_range("2025-01-01", periods=days, freq="B")
    daily_ret = trend / 252
    prices = 500.0 * np.cumprod(np.ones(days) + daily_ret)
    return pd.DataFrame(
        {
            "Close": prices,
            "Open": prices,
            "High": prices,
            "Low": prices,
            "Volume": np.ones(days) * 1e6,
        },
        index=dates,
    )


def _make_vix_df(value: float = 15.0, days: int = 5) -> pd.DataFrame:
    """Build a synthetic VIX DataFrame."""
    dates = pd.bdate_range("2025-07-21", periods=days, freq="B")
    return pd.DataFrame(
        {
            "Close": [value] * days,
            "Open": [value] * days,
            "High": [value] * days,
            "Low": [value] * days,
            "Volume": [1e6] * days,
        },
        index=dates,
    )


def _make_mock_yfinance(spy_df: pd.DataFrame, vix_df: pd.DataFrame | None = None) -> MagicMock:
    """Create a mock yfinance module."""
    mock_yf = MagicMock()
    mock_ticker = MagicMock()
    mock_ticker.history.return_value = spy_df
    mock_yf.Ticker.return_value = mock_ticker
    if vix_df is not None:
        mock_yf.download.return_value = vix_df
    else:
        mock_yf.download.return_value = None
    return mock_yf


# ── get_signal tests ────────────────────────────────────────────
class TestGetSignal:
    """Integration tests for the get_signal function."""

    def test_invested_when_spy_above_sma_and_vix_low(self) -> None:
        """SPY above SMA200 + VIX < 20 -> INVESTED."""
        spy_df = _make_spy_df(250, trend=0.20)
        mock_yf = _make_mock_yfinance(spy_df, _make_vix_df(15.0))

        with patch.dict(sys.modules, {"yfinance": mock_yf}):
            result = get_signal()
        assert isinstance(result, dict)
        assert result["signal"] == "INVESTED"
        assert result["exit_triggered"] is False

    def test_cash_when_spy_below_sma_and_vix_high(self) -> None:
        """SPY below SMA200 + VIX > 20 -> CASH."""
        spy_df = _make_spy_df(250, trend=-0.30)
        mock_yf = _make_mock_yfinance(spy_df, _make_vix_df(30.0))

        with patch.dict(sys.modules, {"yfinance": mock_yf}):
            result = get_signal()
        assert isinstance(result, dict)
        assert result["signal"] == "CASH"
        assert result["exit_triggered"] is True

    def test_invested_when_vix_high_but_spy_above_sma(self) -> None:
        """VIX > 20 but SPY above SMA200 -> INVESTED (both conditions required)."""
        spy_df = _make_spy_df(250, trend=0.20)
        mock_yf = _make_mock_yfinance(spy_df, _make_vix_df(25.0))

        with patch.dict(sys.modules, {"yfinance": mock_yf}):
            result = get_signal()
        assert isinstance(result, dict)
        assert result["signal"] == "INVESTED"

    def test_invested_when_spy_below_sma_but_vix_low(self) -> None:
        """SPY below SMA200 but VIX < 20 -> INVESTED (both conditions required)."""
        spy_df = _make_spy_df(250, trend=-0.30)
        mock_yf = _make_mock_yfinance(spy_df, _make_vix_df(12.0))

        with patch.dict(sys.modules, {"yfinance": mock_yf}):
            result = get_signal()
        assert isinstance(result, dict)
        assert result["signal"] == "INVESTED"

    def test_insufficient_spy_data(self) -> None:
        """Less than 200 days of SPY data -> error string."""
        spy_df = _make_spy_df(50, trend=0.10)
        mock_yf = _make_mock_yfinance(spy_df)

        with patch.dict(sys.modules, {"yfinance": mock_yf}):
            result = get_signal()
        assert isinstance(result, str)
        assert "Insufficient" in result

    def test_vix_download_failure(self) -> None:
        """VIX download returns None -> error string."""
        spy_df = _make_spy_df(250, trend=0.10)
        mock_yf = _make_mock_yfinance(spy_df, vix_df=None)

        with patch.dict(sys.modules, {"yfinance": mock_yf}):
            result = get_signal()
        assert isinstance(result, str)
        assert "VIX" in result

    def test_signal_result_keys(self) -> None:
        """Signal dict contains all expected keys."""
        spy_df = _make_spy_df(250, trend=0.10)
        mock_yf = _make_mock_yfinance(spy_df, _make_vix_df(15.0))

        with patch.dict(sys.modules, {"yfinance": mock_yf}):
            result = get_signal()
        assert isinstance(result, dict)
        expected_keys = {
            "signal",
            "spy_price",
            "spy_sma200",
            "vix",
            "exit_triggered",
            "spy_below_sma",
            "vix_high",
        }
        assert expected_keys == set(result.keys())

    def test_spy_sma200_computation(self) -> None:
        """SPY SMA200 should be a rolling 200-day mean of Close prices."""
        spy_df = _make_spy_df(250, trend=0.0)
        mock_yf = _make_mock_yfinance(spy_df, _make_vix_df(15.0))

        with patch.dict(sys.modules, {"yfinance": mock_yf}):
            result = get_signal()
        assert isinstance(result, dict)
        expected_sma = float(spy_df["Close"].rolling(200).mean().iloc[-1])
        assert result["spy_sma200"] == pytest.approx(expected_sma, rel=0.01)


# ── _download_with_retry tests ──────────────────────────────────
class TestDownloadWithRetry:
    """Tests for the retry helper."""

    def test_success_on_first_try(self) -> None:
        fn = MagicMock(return_value=pd.DataFrame({"x": [1]}))
        result = _download_with_retry(fn)
        assert result is not None
        assert fn.call_count == 1

    def test_retries_on_failure(self) -> None:
        fn = MagicMock(side_effect=[Exception("fail"), pd.DataFrame({"x": [1]})])
        result = _download_with_retry(fn, retries=3, delay=0)
        assert result is not None
        assert fn.call_count == 2

    def test_returns_none_after_all_retries(self) -> None:
        fn = MagicMock(side_effect=Exception("fail"))
        result = _download_with_retry(fn, retries=2, delay=0)
        assert result is None
        assert fn.call_count == 2

    def test_retries_on_empty_result(self) -> None:
        fn = MagicMock(side_effect=[pd.DataFrame(), pd.DataFrame({"x": [1]})])
        result = _download_with_retry(fn, retries=3, delay=0)
        assert result is not None
        assert fn.call_count == 2


# ── State persistence tests ─────────────────────────────────────
class TestStatePersistence:
    """Tests for load_last_state and save_state."""

    def test_save_and_load(self, tmp_path: Path) -> None:
        state = {"signal": "INVESTED", "spy_price": 500.0}
        state_file = tmp_path / ".last_state.json"

        with patch("tools.signal_checker.STATE_FILE", state_file):
            save_state(state)
            loaded = load_last_state()

        assert loaded is not None
        assert loaded["signal"] == "INVESTED"
        assert loaded["spy_price"] == 500.0

    def test_load_returns_none_when_no_file(self, tmp_path: Path) -> None:
        state_file = tmp_path / "nonexistent.json"
        with patch("tools.signal_checker.STATE_FILE", state_file):
            result = load_last_state()
        assert result is None

    def test_load_returns_none_on_corrupt_json(self, tmp_path: Path) -> None:
        state_file = tmp_path / ".last_state.json"
        state_file.write_text("not json{{{")
        with patch("tools.signal_checker.STATE_FILE", state_file):
            result = load_last_state()
        assert result is None


# ── main() integration tests ────────────────────────────────────
class TestMain:
    """Integration tests for the main function."""

    def test_main_exits_zero_when_signal_unchanged(self, tmp_path: Path) -> None:
        """main() exits 0 when signal is the same as last state."""
        spy_df = _make_spy_df(250, trend=0.20)
        mock_yf = _make_mock_yfinance(spy_df, _make_vix_df(15.0))

        state_file = tmp_path / ".last_state.json"
        state_file.write_text(json.dumps({"signal": "INVESTED"}))

        with (
            patch.dict(sys.modules, {"yfinance": mock_yf}),
            patch("tools.signal_checker.STATE_FILE", state_file),
            pytest.raises(SystemExit) as exc_info,
        ):
            main(alert=False)
        assert exc_info.value.code == 0

    def test_main_exits_one_when_signal_changes(self, tmp_path: Path) -> None:
        """main() exits 1 when signal differs from last state."""
        spy_df = _make_spy_df(250, trend=-0.30)
        mock_yf = _make_mock_yfinance(spy_df, _make_vix_df(30.0))

        state_file = tmp_path / ".last_state.json"
        state_file.write_text(json.dumps({"signal": "INVESTED"}))

        with (
            patch.dict(sys.modules, {"yfinance": mock_yf}),
            patch("tools.signal_checker.STATE_FILE", state_file),
            pytest.raises(SystemExit) as exc_info,
        ):
            main(alert=False)
        assert exc_info.value.code == 1

    def test_main_exits_one_on_error(self, tmp_path: Path) -> None:
        """main() exits 1 when signal cannot be determined."""
        spy_df = _make_spy_df(50)
        mock_yf = _make_mock_yfinance(spy_df)

        state_file = tmp_path / ".last_state.json"
        with (
            patch.dict(sys.modules, {"yfinance": mock_yf}),
            patch("tools.signal_checker.STATE_FILE", state_file),
            pytest.raises(SystemExit) as exc_info,
        ):
            main(alert=False)
        assert exc_info.value.code == 1
