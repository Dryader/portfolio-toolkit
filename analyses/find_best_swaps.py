#!/usr/bin/env python3
"""
Find the best stock swaps for an equal-weight portfolio.

Uses exhaustive combination testing with walk-forward validation.

Usage:
    python -m analyses.find_best_swaps
    python -m analyses.find_best_swaps --max-swaps 4 --wf-threshold 0.625

The script:
1. Loads Koyfin screener CSVs to build a candidate universe
2. Tests every candidate against every portfolio position
3. Validates each swap with walk-forward (OOS)
4. Builds the optimal portfolio through greedy validated swaps
"""

import argparse
import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.backtest import (
    compute_stats,
    get_portfolio_returns,
    load_prices,
)
from src.config import get_holdings, load_config
from src.validation import walk_forward_annual

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="yfinance")

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ════════════════════════════════════════════════════════════════
# DEFAULT CONFIGURATION — override via portfolio.yaml or CLI
# ════════════════════════════════════════════════════════════════
DEFAULT_SCREEN_FILES = {
    "GrowthMomentum": "data/koyfin_growth_momentum.csv",
    "Quality": "data/koyfin_quality.csv",
}

DEFAULT_PORTFOLIO = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
    "NVDA",
    "LLY",
    "JPM",
    "V",
    "MA",
    "COST",
    "HD",
    "PG",
    "JNJ",
    "XOM",
]


# ── Helpers ─────────────────────────────────────────────────────
def parse_koyfin_csv(path: str | Path) -> list[str]:
    """Parse a Koyfin screener CSV export and return list of tickers.

    Args:
        path: Path to the CSV file.

    Returns:
        List of ticker symbols.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Screen file not found: {path}")

    with open(path) as f:
        lines = f.readlines()

    tickers = []
    for line in lines[1:]:
        if not line.strip():
            continue
        if any(line.startswith(x) for x in ["Range", "Median", "Sum", "Weighted"]):
            continue
        parts = [p.strip() for p in line.split(",")]
        ticker = parts[0].split("|")[-1] if "|" in parts[0] else parts[0]
        if ticker and len(ticker) <= 6 and not ticker.isdigit():
            tickers.append(ticker)

    return tickers


def get_individual_sharpe(ticker: str, price_df: pd.DataFrame) -> float | None:
    """Compute 5-year Sharpe ratio for a single stock.

    Args:
        ticker: Stock ticker symbol.
        price_df: DataFrame of adjusted close prices.

    Returns:
        Sharpe ratio, or None if insufficient data.
    """
    if ticker not in price_df.columns:
        return None
    p = price_df[ticker].dropna()
    ret = p.pct_change().dropna()
    r5y = ret.tail(252 * 5) if len(ret) > 252 * 5 else ret
    if len(r5y) < 252:
        return None
    cagr = (1 + r5y).prod() ** (252 / len(r5y)) - 1
    vol = r5y.std() * np.sqrt(252)
    return cagr / vol if vol > 0 else 0.0


def _load_portfolio_from_config() -> list[str]:
    """Load portfolio holdings from portfolio.yaml if available.

    Returns:
        List of ticker symbols, or DEFAULT_PORTFOLIO if config not found.
    """
    try:
        config = load_config()
        return get_holdings(config)
    except (KeyError, FileNotFoundError):
        logger.debug("Could not load portfolio from config, using defaults")
        return DEFAULT_PORTFOLIO


# ── Main ────────────────────────────────────────────────────────
def main(max_swaps: int = 5, wf_threshold: float = 0.625) -> None:
    """Run the swap optimization analysis.

    Args:
        max_swaps: Maximum number of swaps to attempt.
        wf_threshold: Minimum walk-forward win ratio to accept a swap.
    """
    print("Loading price data...")
    price_df, rejected = load_prices()
    print(f"  {len(price_df.columns)} clean tickers loaded")
    print(f"  {len(rejected)} filtered out (delisted/penny)")

    # Parse screens to build candidate universe
    candidates: set[str] = set()
    for name, path in DEFAULT_SCREEN_FILES.items():
        try:
            screen_tickers = parse_koyfin_csv(PROJECT_ROOT / path)
            current = _load_portfolio_from_config()
            valid = [t for t in screen_tickers if t in price_df.columns and t not in current]
            candidates.update(valid)
            print(f"  {name}: {len(screen_tickers)} in CSV, {len(valid)} valid")
        except FileNotFoundError:
            logger.warning("Screen file not found: %s — skipping", path)

    candidates_list = sorted(candidates)
    print(f"  Total candidates: {len(candidates_list)}")

    # Baseline
    current = _load_portfolio_from_config()
    current = [t for t in current if t in price_df.columns]
    c_ret = get_portfolio_returns(price_df, current)
    c_stats = compute_stats(c_ret)

    if c_stats is None:
        logger.error("Insufficient data to compute baseline stats")
        return

    print(f"\nBaseline: {c_stats['sharpe']:.3f} Sharpe, {c_stats['cagr'] * 100:+.1f}% CAGR")

    # ── Single-stock swaps ─────────────────────────────────────
    print("\n" + "=" * 80)
    print("TESTING SINGLE-STOCK SWAPS...")
    print("=" * 80)

    single_swaps = _test_single_swaps(current, candidates_list, price_df, c_ret, c_stats)

    print("\nTop 20 single-stock swaps:")
    print(
        "%-3s %-8s %-8s %10s %8s %8s %8s"
        % ("#", "SELL", "BUY", "Composite", "Sharpe", "CAGR", "WF")
    )
    print("-" * 60)
    for i, s in enumerate(single_swaps[:20]):
        wf_pct = s["wf_wins"] / s["wf_total"] * 100 if s["wf_total"] > 0 else 0
        marker = " <<<" if wf_pct >= 62.5 and s["composite"] > 0 else ""
        print(
            "%3d %-8s %-8s %10.4f %8.3f %+7.1f%% %3d/%d%s"
            % (
                i + 1,
                s["sell"],
                s["buy"],
                s["composite"],
                s["sharpe"],
                s["cagr"] * 100,
                s["wf_wins"],
                s["wf_total"],
                marker,
            )
        )

    # ── Greedy multi-swap ──────────────────────────────────────
    print("\n" + "=" * 80)
    print("BUILDING OPTIMAL PORTFOLIO (greedy, walk-forward validated)...")
    print("=" * 80)

    optimal, swaps_made = _build_optimal_portfolio(
        current, candidates_list, price_df, c_stats, max_swaps, wf_threshold
    )

    # ── Final ──────────────────────────────────────────────────
    _print_final_results(optimal, swaps_made, c_stats, price_df)


def _test_single_swaps(
    current: list[str],
    candidates: list[str],
    price_df: pd.DataFrame,
    c_ret: pd.Series,
    c_stats: dict[str, Any],
) -> list[dict[str, Any]]:
    """Test all single-stock swap combinations.

    Args:
        current: Current portfolio tickers.
        candidates: Candidate replacement tickers.
        price_df: Price DataFrame.
        c_ret: Current portfolio returns.
        c_stats: Current portfolio stats.

    Returns:
        Sorted list of swap result dicts.
    """
    single_swaps: list[dict[str, Any]] = []

    for pos_idx, stock in enumerate(current):
        for cand in candidates:
            new_port = list(current)
            new_port[pos_idx] = cand
            try:
                n_ret = get_portfolio_returns(price_df, new_port)
            except ValueError:
                continue
            n_stats = compute_stats(n_ret)
            if not n_stats:
                continue

            wf_wins, wf_total, _ = walk_forward_annual(c_ret, n_ret)

            composite = (
                (n_stats["sharpe"] - c_stats["sharpe"]) * 0.3
                + (n_stats["sortino"] - c_stats["sortino"]) * 0.3
                + (n_stats["calmar"] - c_stats["calmar"]) * 0.2
                + (n_stats["cagr"] - c_stats["cagr"]) * 0.1
                - (n_stats["maxdd"] - c_stats["maxdd"]) * 0.1
            )

            single_swaps.append(
                {
                    "sell": stock,
                    "buy": cand,
                    "composite": composite,
                    "wf_wins": wf_wins,
                    "wf_total": wf_total,
                    "sharpe": n_stats["sharpe"],
                    "cagr": n_stats["cagr"],
                    "maxdd": n_stats["maxdd"],
                }
            )

    single_swaps.sort(key=lambda x: x["composite"], reverse=True)
    return single_swaps


def _build_optimal_portfolio(
    current: list[str],
    candidates: list[str],
    price_df: pd.DataFrame,
    c_stats: dict[str, Any],
    max_swaps: int,
    wf_threshold: float,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Build the optimal portfolio through greedy validated swaps.

    Args:
        current: Current portfolio tickers.
        candidates: Candidate replacement tickers.
        price_df: Price DataFrame.
        c_stats: Current portfolio stats.
        max_swaps: Maximum swaps to attempt.
        wf_threshold: Minimum walk-forward win ratio.

    Returns:
        Tuple of (optimal_portfolio, swaps_made).
    """
    optimal = list(current)
    swaps_made: list[dict[str, Any]] = []
    original_set = set(current)

    for swap_num in range(max_swaps):
        best: dict[str, Any] | None = None
        best_score = 0.0

        for pos_idx, stock in enumerate(optimal):
            if stock not in original_set:
                continue
            for cand in candidates:
                if cand in optimal:
                    continue

                new_port = list(optimal)
                new_port[pos_idx] = cand
                try:
                    n_ret = get_portfolio_returns(price_df, new_port)
                except ValueError:
                    continue
                n_stats = compute_stats(n_ret)
                if not n_stats:
                    continue

                prev_ret = get_portfolio_returns(price_df, optimal)
                wf_wins, wf_total, _ = walk_forward_annual(prev_ret, n_ret)

                if wf_total < 5 or wf_wins / wf_total < wf_threshold:
                    continue

                composite = (
                    (n_stats["sharpe"] - c_stats["sharpe"]) * 0.3
                    + (n_stats["sortino"] - c_stats["sortino"]) * 0.3
                    + (n_stats["calmar"] - c_stats["calmar"]) * 0.2
                    + (n_stats["cagr"] - c_stats["cagr"]) * 0.1
                    - (n_stats["maxdd"] - c_stats["maxdd"]) * 0.1
                )

                if composite > best_score:
                    best_score = composite
                    best = {
                        "pos_idx": pos_idx,
                        "sell": stock,
                        "buy": cand,
                        "stats": n_stats,
                        "composite": composite,
                        "wf": f"{wf_wins}/{wf_total}",
                    }

        if best and best_score > 0:
            optimal[best["pos_idx"]] = best["buy"]
            swaps_made.append(best)
            s = best["stats"]
            print(
                f"\n  Swap {swap_num + 1}: SELL {best['sell']} -> BUY {best['buy']} (WF: {best['wf']})"
            )
            print(
                f"    Sharpe={s['sharpe']:.3f} CAGR={s['cagr'] * 100:+.1f}% MaxDD={s['maxdd'] * 100:.1f}%"
            )
        else:
            print(f"\n  No more validated swaps. Stopped at {swap_num}.")
            break

    return optimal, swaps_made


def _print_final_results(
    optimal: list[str],
    swaps_made: list[dict[str, Any]],
    c_stats: dict[str, Any],
    price_df: pd.DataFrame,
) -> None:
    """Print the final optimization results.

    Args:
        optimal: Final portfolio tickers.
        swaps_made: List of swap result dicts.
        c_stats: Current portfolio stats.
        price_df: Price DataFrame.
    """
    print("\n" + "=" * 80)
    print("FINAL RESULT")
    print("=" * 80)

    final_ret = get_portfolio_returns(price_df, optimal)
    final_stats = compute_stats(final_ret)

    print("\n  Swaps: %s" % ", ".join([f"{s['sell']}->{s['buy']}" for s in swaps_made]))
    print("  Portfolio: %s" % ", ".join(optimal))

    if final_stats:
        print("\n  %-12s %10s %10s %10s" % ("Metric", "Current", "Optimal", "Delta"))
        print("  " + "-" * 45)
        for m in ["sharpe", "sortino", "calmar"]:
            print(
                "  %-12s %10.3f %10.3f %+.3f"
                % (m.upper(), c_stats[m], final_stats[m], final_stats[m] - c_stats[m])
            )
        for m in ["cagr", "vol", "maxdd"]:
            print(
                "  %-12s %9.2f%% %9.2f%% %+.2f%%"
                % (
                    m.upper(),
                    c_stats[m] * 100,
                    final_stats[m] * 100,
                    (final_stats[m] - c_stats[m]) * 100,
                )
            )

    # Check individual quality
    print("\n  Individual stock check:")
    for s in swaps_made:
        sell_sh = get_individual_sharpe(s["sell"], price_df)
        buy_sh = get_individual_sharpe(s["buy"], price_df)
        better = "Y" if buy_sh and sell_sh and buy_sh > sell_sh else "N"
        print(
            f"    SELL {s['sell']} ({sell_sh or 0:.3f}) -> BUY {s['buy']} ({buy_sh or 0:.3f}) {better}"
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Find optimal stock swaps for a portfolio")
    parser.add_argument("--max-swaps", type=int, default=5, help="Maximum swaps to attempt")
    parser.add_argument(
        "--wf-threshold", type=float, default=0.625, help="Walk-forward win threshold"
    )
    args = parser.parse_args()
    main(args.max_swaps, args.wf_threshold)
