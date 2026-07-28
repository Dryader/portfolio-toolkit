#!/usr/bin/env python3
"""
Core backtest engine for equal-weight portfolios with quarterly rebalancing.

Provides:
- Price data loading from EODHD CSV cache or yfinance
- Equal-weight portfolio return computation
- Timing model (SPY < 200 SMA AND VIX > 20 -> cash)
- Performance statistics (Sharpe, Sortino, Calmar, CAGR, MaxDD)
"""

import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import get_cache_dir, get_current_year

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="yfinance")

logger = logging.getLogger(__name__)

# ── Configuration ──────────────────────────────────────────────
DEFAULT_START = "2016-01-01"
DEFAULT_REBAL = "QS"  # quarterly start
CASH_TICKER = "BIL"
TIMING_SIGNAL_DESCRIPTION = "VIX > 20 AND SPY < 200SMA"


# ── Data Loading ───────────────────────────────────────────────
def load_prices(
    cache_dir: str | None = None,
    filter_penny: bool = True,
    filter_delisted: bool = True,
) -> tuple[pd.DataFrame, list[tuple[str, str, Any]]]:
    """Load all price data from EODHD cache directory.

    Args:
        cache_dir: Path to CSV cache directory. Falls back to config/env default.
        filter_penny: Exclude stocks with first price < $1.
        filter_delisted: Exclude stocks whose data ends before current year.

    Returns:
        Tuple of (price_df, rejected) where price_df is a DataFrame of adjusted
        close prices indexed by date, and rejected is a list of (ticker, reason, detail).

    Raises:
        FileNotFoundError: If cache directory does not exist.
    """
    cache_dir = cache_dir or get_cache_dir()
    cache_path = Path(cache_dir)

    if not cache_path.exists():
        raise FileNotFoundError(f"Cache directory not found: {cache_dir}")

    prices: dict[str, pd.Series] = {}
    rejected: list[tuple[str, str, Any]] = []
    current_year = get_current_year()

    csv_files = list(cache_path.glob("*.csv"))
    logger.info("Scanning %d CSV files in %s", len(csv_files), cache_dir)
    logger.debug(
        "Filter settings: filter_penny=%s, filter_delisted=%s", filter_penny, filter_delisted
    )

    for f in csv_files:
        ticker = f.stem
        try:
            df = pd.read_csv(f, index_col=0, parse_dates=True)
        except Exception as e:
            logger.debug("Skipping %s: %s", f.name, e)
            continue

        if len(df) < 500:
            continue

        # Find adjusted_close column
        col = _find_price_column(df)
        if col is None:
            continue

        s = df[col].dropna()

        # Quality filters
        if filter_delisted and s.index.max() < pd.Timestamp(f"{current_year}-01-01"):
            rejected.append((ticker, "delisted", s.index.max().date()))
            continue

        if filter_penny and s.iloc[0] < 1.0:
            rejected.append((ticker, "penny", s.iloc[0]))
            continue

        prices[ticker] = s

    price_df = pd.DataFrame(prices)
    price_df.index = pd.to_datetime(price_df.index)
    price_df = price_df.sort_index()
    price_df = price_df.loc[~price_df.index.duplicated(keep="first")]
    price_df = price_df.loc[:, ~price_df.columns.duplicated(keep="first")]

    logger.info("Loaded %d clean tickers, filtered %d", len(price_df.columns), len(rejected))
    return price_df, rejected


def _find_price_column(df: pd.DataFrame) -> str | None:
    """Find the adjusted close column in a price DataFrame.

    Args:
        df: DataFrame loaded from CSV.

    Returns:
        Column name or None if not found.
    """
    if "adjusted_close" in df.columns:
        return "adjusted_close"
    for c in df.columns:
        if "adjusted" in c.lower() and "close" in c.lower():
            return c
    if len(df.columns) > 0:
        return df.columns[0]
    return None


def get_portfolio_returns(price_df: pd.DataFrame, tickers: list[str]) -> pd.Series:
    """Compute equal-weight portfolio daily returns.

    Args:
        price_df: DataFrame of adjusted close prices.
        tickers: List of ticker symbols to include.

    Returns:
        Series of daily portfolio returns.

    Raises:
        ValueError: If fewer than 3 stocks have available data.
    """
    avail = [t for t in tickers if t in price_df.columns]
    if len(avail) < 3:
        raise ValueError(f"Need at least 3 stocks with data. Got {len(avail)}: {avail}")
    missing = set(tickers) - set(avail)
    if missing:
        logger.warning("%d stocks not in price data: %s", len(missing), missing)
    return price_df[avail].pct_change().mean(axis=1).dropna()


def get_timing_mask(price_df: pd.DataFrame) -> pd.Series:
    """Compute the timing model mask.

    Exit to cash when SPY < 200-day SMA AND VIX > 20.

    Args:
        price_df: DataFrame of adjusted close prices (must contain SPY).

    Returns:
        Boolean Series. True = invested, False = cash.

    Raises:
        ValueError: If SPY is not in price data.
        RuntimeError: If VIX data cannot be obtained.
    """
    if "SPY" not in price_df.columns:
        raise ValueError("SPY not in price data — cannot compute timing mask")

    spy = price_df["SPY"]
    sma200 = spy.rolling(200).mean()

    vix = _load_vix(spy)
    vix_aligned = vix.reindex(spy.index).ffill()
    bear_days = (spy < sma200) & (vix_aligned > 20)
    n_bear = int(bear_days.sum())
    n_total = len(bear_days.dropna())
    logger.info(
        "Timing mask: %d/%d bear days (%.1f%%) — VIX>20 AND SPY<SMA200",
        n_bear,
        n_total,
        n_bear / n_total * 100 if n_total else 0,
    )
    return ~bear_days  # True = in market


def _load_vix(spy: pd.Series) -> pd.Series:
    """Load VIX data from cache or yfinance.

    Args:
        spy: SPY price series (used for index alignment hints).

    Returns:
        VIX price series.

    Raises:
        RuntimeError: If VIX data cannot be obtained from any source.
    """
    # Try cache first
    cache_dir = get_cache_dir()
    cache_path = Path(cache_dir)
    for f in cache_path.glob("*VIX*"):
        if f.suffix == ".csv":
            try:
                vix_df = pd.read_csv(f, index_col=0, parse_dates=True)
                vix_col = (
                    "adjusted_close" if "adjusted_close" in vix_df.columns else vix_df.columns[0]
                )
                vix = vix_df[vix_col].dropna()
                logger.debug("Loaded VIX from cache: %s", f.name)
                return vix
            except Exception as e:
                logger.debug("Failed to load VIX from %s: %s", f.name, e)

    # Fallback: download from yfinance
    try:
        import yfinance as yf

        vix_data = yf.download("^VIX", start="2016-01-01", progress=False)
        vix = vix_data["Close"]
        if isinstance(vix, pd.DataFrame):
            vix = vix.iloc[:, 0]
        logger.debug("Loaded VIX from yfinance")
        return vix
    except ImportError:
        raise RuntimeError(
            "yfinance not installed. Install it or provide VIX.INDX.csv in cache."
        ) from None
    except Exception as e:
        raise RuntimeError(f"Cannot get VIX data: {e}") from e


def apply_timing(
    port_returns: pd.Series,
    timing_mask: pd.Series,
    price_df: pd.DataFrame,
) -> pd.Series:
    """Apply the timing model to portfolio returns.

    When timing says exit (mask=False), use CASH_TICKER returns instead.

    Args:
        port_returns: Portfolio daily returns.
        timing_mask: Boolean Series (True = invested).
        price_df: DataFrame of adjusted close prices.

    Returns:
        Series of timing-adjusted returns.
    """
    common = port_returns.index.intersection(timing_mask.index)
    pr = port_returns.loc[common]
    tm = timing_mask.loc[common]

    # Cash returns
    if CASH_TICKER in price_df.columns:
        cash_ret = price_df[CASH_TICKER].pct_change().dropna()
        common2 = common.intersection(cash_ret.index)
        pr = pr.loc[common2]
        tm = tm.loc[common2]
        cr = cash_ret.loc[common2]
    else:
        cr = pd.Series(0.0001, index=pr.index)  # ~2.5% annual fallback

    return pd.Series(np.where(tm, pr, cr), index=pr.index)


# ── Statistics ─────────────────────────────────────────────────
def compute_stats(returns: pd.Series) -> dict[str, Any] | None:
    """Compute comprehensive performance metrics.

    Args:
        returns: Series of daily portfolio returns.

    Returns:
        Dict with sharpe, sortino, calmar, cagr, vol, maxdd, yearly,
        or None if insufficient data (< 252 observations).
    """
    r = returns.dropna()
    if len(r) < 252:
        logger.debug("Insufficient data for stats: %d observations (need >= 252)", len(r))
        return None

    n_years = len(r) / 252
    cagr = (1 + r).prod() ** (1 / n_years) - 1
    vol = r.std() * np.sqrt(252)
    sharpe = cagr / vol if vol > 0 else 0.0

    downside = r[r < 0].std() * np.sqrt(252)
    sortino = cagr / downside if downside > 0 else 0.0

    cum = (1 + r).cumprod()
    maxdd = ((cum - cum.cummax()) / cum.cummax()).min()
    calmar = cagr / abs(maxdd) if maxdd != 0 else 0.0

    current_year = get_current_year()
    yearly: dict[int, float] = {}
    for y in range(2016, current_year + 1):
        yr = r[r.index.year == y]
        if len(yr) > 50:
            yearly[y] = (1 + yr).prod() - 1

    return {
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "cagr": cagr,
        "vol": vol,
        "maxdd": maxdd,
        "yearly": yearly,
    }


def format_stats(stats: dict[str, Any] | None) -> str:
    """Return formatted string of key metrics.

    Args:
        stats: Stats dict from compute_stats(), or None.

    Returns:
        Formatted metrics string, or a fallback message if stats is None.
    """
    if stats is None:
        return "Insufficient data to compute statistics"
    return "Sharpe=%.3f Sortino=%.3f Calmar=%.3f CAGR=+%.1f%% MaxDD=%.1f%% Vol=%.1f%%" % (
        stats["sharpe"],
        stats["sortino"],
        stats["calmar"],
        stats["cagr"] * 100,
        stats["maxdd"] * 100,
        stats["vol"] * 100,
    )


# ── Quick run ──────────────────────────────────────────────────
def run_backtest(
    tickers: list[str],
    use_timing: bool = True,
    cache_dir: str | None = None,
) -> dict[str, Any] | None:
    """Run a complete backtest for a portfolio.

    Args:
        tickers: List of stock ticker symbols.
        use_timing: Whether to apply the timing model.
        cache_dir: Path to price cache directory.

    Returns:
        Stats dict from compute_stats(), or None if insufficient data.
    """
    price_df, rejected = load_prices(cache_dir)

    logger.info("Loaded %d clean tickers", len(price_df.columns))
    if rejected:
        logger.info("Filtered out %d bad tickers", len(rejected))

    returns = get_portfolio_returns(price_df, tickers)
    logger.info("Portfolio returns computed: %d observations", len(returns))

    if use_timing:
        timing_mask = get_timing_mask(price_df)
        returns = apply_timing(returns, timing_mask, price_df)

    stats = compute_stats(returns)
    formatted = format_stats(stats)
    print(formatted)
    return stats


# ── CLI ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    tickers = sys.argv[1:] if len(sys.argv) > 1 else ["SPY", "QQQ", "IWM"]

    # Validate ticker format
    valid_tickers = []
    for t in tickers:
        t_upper = t.upper().strip()
        if t_upper.isalpha() and len(t_upper) <= 6:
            valid_tickers.append(t_upper)
        else:
            logger.warning("Skipping invalid ticker: %s", t)

    if not valid_tickers:
        logger.error("No valid tickers provided. Usage: python backtest.py AAPL MSFT GOOGL")
        sys.exit(1)

    run_backtest(valid_tickers)
