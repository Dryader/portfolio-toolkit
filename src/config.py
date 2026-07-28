"""
Configuration loader — reads portfolio.yaml and environment variables.
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "portfolio.yaml"


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load configuration from portfolio.yaml with environment variable overrides.

    Args:
        path: Path to YAML config file. Defaults to portfolio.yaml in project root.

    Returns:
        Merged configuration dictionary.
    """
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    config: dict[str, Any] = {}

    if path.exists():
        with open(path) as f:
            config = yaml.safe_load(f) or {}
        logger.debug("Loaded config from %s", path)
    else:
        logger.warning("Config file not found: %s — using defaults", path)

    # Environment variable overrides
    cache_dir = os.environ.get("PRICE_CACHE_DIR")
    if cache_dir:
        config.setdefault("data", {})["cache_directory"] = cache_dir

    return config


def get_cache_dir(config: dict[str, Any] | None = None) -> str:
    """Resolve the price cache directory from config or environment.

    Args:
        config: Configuration dictionary (loaded from portfolio.yaml).

    Returns:
        Expanded cache directory path.
    """
    if config and "data" in config and "cache_directory" in config["data"]:
        return os.path.expanduser(config["data"]["cache_directory"])
    return os.path.expanduser("~/.hermes/cache/eodhd_prices")


def get_current_year() -> int:
    """Return the current year — single source of truth for year ranges."""
    return datetime.now().year


def get_holdings(config: dict[str, Any]) -> list[str]:
    """Extract portfolio holdings from config.

    Args:
        config: Configuration dictionary.

    Returns:
        List of ticker symbols.

    Raises:
        KeyError: If portfolio.holdings is missing from config.
    """
    try:
        holdings = config["portfolio"]["holdings"]
        if not isinstance(holdings, list) or not holdings:
            raise ValueError("portfolio.holdings must be a non-empty list of tickers")
        return [str(t).upper() for t in holdings]
    except KeyError as e:
        raise KeyError(
            "portfolio.holdings not found in config. "
            "Ensure portfolio.yaml has a 'portfolio.holdings' section."
        ) from e
