"""Tests for src/config.py — configuration loader."""

import pytest
import yaml

from src.config import get_cache_dir, get_current_year, get_holdings, load_config


class TestLoadConfig:
    """Tests for load_config."""

    def test_loads_valid_yaml(self, sample_config, tmp_path):
        config_path = tmp_path / "portfolio.yaml"
        with open(config_path, "w") as f:
            yaml.dump(sample_config, f)

        result = load_config(config_path)
        assert result["portfolio"]["holdings"] == ["AAPL", "MSFT", "GOOGL"]

    def test_missing_file_returns_empty(self, tmp_path):
        result = load_config(tmp_path / "nonexistent.yaml")
        assert result == {}

    def test_env_override_cache_dir(self, sample_config, tmp_path, monkeypatch):
        config_path = tmp_path / "portfolio.yaml"
        with open(config_path, "w") as f:
            yaml.dump(sample_config, f)

        monkeypatch.setenv("PRICE_CACHE_DIR", "/custom/cache")
        result = load_config(config_path)
        assert result["data"]["cache_directory"] == "/custom/cache"


class TestGetCacheDir:
    """Tests for get_cache_dir."""

    def test_from_config(self):
        config = {"data": {"cache_directory": "/my/cache"}}
        assert get_cache_dir(config) == "/my/cache"

    def test_default_fallback(self):
        result = get_cache_dir(None)
        assert "hermes" in result or "cache" in result


class TestGetCurrentYear:
    """Tests for get_current_year."""

    def test_returns_int(self):
        year = get_current_year()
        assert isinstance(year, int)
        assert 2020 <= year <= 2030


class TestGetHoldings:
    """Tests for get_holdings."""

    def test_valid_config(self, sample_config):
        holdings = get_holdings(sample_config)
        assert holdings == ["AAPL", "MSFT", "GOOGL"]

    def test_uppercases_tickers(self):
        config = {"portfolio": {"holdings": ["aapl", "msft"]}}
        assert get_holdings(config) == ["AAPL", "MSFT"]

    def test_missing_holdings_raises(self):
        with pytest.raises(KeyError, match="portfolio.holdings not found"):
            get_holdings({"portfolio": {}})

    def test_empty_holdings_raises(self):
        with pytest.raises(ValueError, match="non-empty list"):
            get_holdings({"portfolio": {"holdings": []}})

    def test_missing_portfolio_raises(self):
        with pytest.raises(KeyError):
            get_holdings({})
