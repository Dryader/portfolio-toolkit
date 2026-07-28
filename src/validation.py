#!/usr/bin/env python3
"""
Validation framework for portfolio improvements.

Provides:
- Walk-forward out-of-sample testing (annual and monthly)
- Block bootstrap for Sharpe ratio comparison
- Paired t-test on monthly returns
- Multiple testing correction (Bonferroni)
- Scorecard pass/fail checklist
"""

import logging
from math import comb
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, ttest_1samp

from src.config import get_current_year

logger = logging.getLogger(__name__)


def walk_forward_annual(
    current_returns: pd.Series,
    new_returns: pd.Series,
    years: range | None = None,
) -> tuple[int, int, list[tuple[int, float, float, str]]]:
    """Test if new beats current in each year (out-of-sample).

    Args:
        current_returns: Daily returns of the current portfolio.
        new_returns: Daily returns of the proposed portfolio.
        years: Range of years to test. Defaults to 2019 through current year.

    Returns:
        Tuple of (wins, total, details) where details is a list of
        (year, current_sharpe, new_sharpe, winner) tuples.
    """
    if years is None:
        years = range(2019, get_current_year() + 1)

    wins = 0
    total = 0
    details: list[tuple[int, float, float, str]] = []

    logger.info("Running walk-forward annual test for years %s", years)

    for y in years:
        c = current_returns[current_returns.index.year == y]
        n = new_returns[new_returns.index.year == y]

        if len(c) < 50 or len(n) < 50:
            continue

        c_sh = c.mean() / c.std() * np.sqrt(252) if c.std() > 0 else 0.0
        n_sh = n.mean() / n.std() * np.sqrt(252) if n.std() > 0 else 0.0

        winner = "NEW" if n_sh > c_sh else "CURRENT"
        if n_sh > c_sh:
            wins += 1
        total += 1
        details.append((y, c_sh, n_sh, winner))

    logger.info(
        "Walk-forward annual: %d/%d wins (%.1f%%)", wins, total, wins / total * 100 if total else 0
    )
    return wins, total, details


def walk_forward_monthly(
    current_returns: pd.Series,
    new_returns: pd.Series,
) -> tuple[int, int]:
    """Monthly walk-forward testing (more granular windows).

    Args:
        current_returns: Daily returns of the current portfolio.
        new_returns: Daily returns of the proposed portfolio.

    Returns:
        Tuple of (wins, total) for monthly windows.
    """
    wins = 0
    total = 0

    logger.info("Running walk-forward monthly test")

    for y in range(2019, get_current_year() + 1):
        for m in range(1, 13):
            start = pd.Timestamp(f"{y}-{m:02d}-01")
            end = start + pd.DateOffset(months=1) - pd.Timedelta(days=1)

            c = current_returns.loc[start:end]
            n = new_returns.loc[start:end]

            if len(c) < 15 or len(n) < 15:
                continue

            c_ret = (1 + c).prod() - 1
            n_ret = (1 + n).prod() - 1

            if n_ret > c_ret:
                wins += 1
            total += 1

    logger.info(
        "Walk-forward monthly: %d/%d wins (%.1f%%)", wins, total, wins / total * 100 if total else 0
    )
    return wins, total


def bootstrap_sharpe(
    current_returns: pd.Series,
    new_returns: pd.Series,
    block: int = 21,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float, np.ndarray]:
    """Block bootstrap: resample daily returns and compute Sharpe difference.

    Args:
        current_returns: Daily returns of the current portfolio.
        new_returns: Daily returns of the proposed portfolio.
        block: Block size in days for block bootstrap.
        n_resamples: Number of bootstrap iterations.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (p_better, median_diff, diffs_array) where p_better is the
        probability that the new portfolio has a higher Sharpe ratio.
    """
    rng = np.random.default_rng(seed)

    logger.info("Running block bootstrap: %d resamples, block=%d", n_resamples, block)

    cv = current_returns.values
    nv = new_returns.values
    n = min(len(cv), len(nv))
    cv, nv = cv[:n], nv[:n]

    diffs = []
    for _ in range(n_resamples):
        nb = n // block + 1
        starts = rng.integers(0, n - block, nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]

        c_std = cv[idx].std()
        n_std = nv[idx].std()
        c_sh = cv[idx].mean() / c_std * np.sqrt(252) if c_std > 0 else 0.0
        n_sh = nv[idx].mean() / n_std * np.sqrt(252) if n_std > 0 else 0.0
        diffs.append(n_sh - c_sh)

    diffs_arr = np.array(diffs)
    p_better = float(1 - (diffs_arr <= 0).mean())
    logger.info(
        "Bootstrap result: P(new > current) = %.3f, median diff = %.4f",
        p_better,
        float(np.median(diffs_arr)),
    )
    return p_better, float(np.median(diffs_arr)), diffs_arr


def paired_t_test(
    current_returns: pd.Series,
    new_returns: pd.Series,
) -> tuple[float | None, float | None, np.ndarray | None]:
    """Monthly paired t-test comparing two portfolios.

    Args:
        current_returns: Daily returns of the current portfolio.
        new_returns: Daily returns of the proposed portfolio.

    Returns:
        Tuple of (t_stat, p_value, diff_array) or (None, None, None) if
        insufficient monthly data.
    """
    c_m = current_returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    n_m = new_returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)

    common = c_m.index.intersection(n_m.index)
    if len(common) < 12:
        logger.debug("Insufficient monthly data for t-test: %d months", len(common))
        return None, None, None

    diff = n_m.loc[common].values - c_m.loc[common].values
    t, p = ttest_1samp(diff, 0)
    return float(t), float(p), diff


def multiple_testing_correction(
    n_tests: int,
    walk_forward_wins: int,
    walk_forward_total: int,
) -> dict[str, Any]:
    """Compute Bonferroni correction and probability of chance finding.

    Args:
        n_tests: Number of combinations tested.
        walk_forward_wins: Number of out-of-sample wins.
        walk_forward_total: Total out-of-sample windows.

    Returns:
        Dict with wf_p, bonferroni_p, p_chance, needed_wins, n_tests.
    """
    # Single-trial WF p-value
    wf_p = binomtest(walk_forward_wins, walk_forward_total, 0.5).pvalue

    # Bonferroni
    bonf_p = min(wf_p * n_tests, 1.0)

    # P(any of n_tests gets this many wins by chance)
    p_one = sum(
        comb(walk_forward_total, k) * 0.5**walk_forward_total
        for k in range(walk_forward_wins, walk_forward_total + 1)
    )
    p_any = 1 - (1 - p_one) ** n_tests

    # What WF win count would be significant after Bonferroni?
    needed_wins = walk_forward_wins
    for w in range(walk_forward_wins, walk_forward_total + 1):
        p = binomtest(w, walk_forward_total, 0.5).pvalue
        if p * n_tests < 0.05:
            needed_wins = w
            break

    return {
        "wf_p": wf_p,
        "bonferroni_p": bonf_p,
        "p_chance": p_any,
        "needed_wins": needed_wins,
        "n_tests": n_tests,
    }


def scorecard_checks(
    current_stats: dict[str, Any],
    new_stats: dict[str, Any],
    walk_forward_wins: int,
    walk_forward_total: int,
    swapped_in_tickers: list[str],
    price_df: pd.DataFrame | None,
    all_swaps_individually_better: bool,
) -> tuple[dict[str, bool], int]:
    """Run all validation checks and return pass/fail results.

    Args:
        current_stats: Stats dict for the current portfolio.
        new_stats: Stats dict for the proposed portfolio.
        walk_forward_wins: Number of OOS wins.
        walk_forward_total: Total OOS windows.
        swapped_in_tickers: Tickers that were swapped in.
        price_df: Price DataFrame (for survivorship bias check).
        all_swaps_individually_better: Whether all individual swaps improved.

    Returns:
        Tuple of (checks_dict, passed_count).
    """
    checks: dict[str, bool] = {}

    c = current_stats
    n = new_stats

    checks["Sharpe improvement"] = n["sharpe"] > c["sharpe"]
    checks["CAGR improvement"] = n["cagr"] > c["cagr"]
    checks["MaxDD improvement"] = n["maxdd"] > c["maxdd"]
    checks["Walk-forward >= 62.5%"] = (
        walk_forward_wins / walk_forward_total >= 0.625 if walk_forward_total > 0 else False
    )
    checks["Walk-forward = 100%"] = walk_forward_wins == walk_forward_total

    # Bootstrap
    if "bootstrap_p" in n:
        checks["Bootstrap P > 95%"] = n["bootstrap_p"] > 0.95
        checks["Bootstrap P > 90%"] = n["bootstrap_p"] > 0.90

    # Individual stocks
    checks["All individually better"] = all_swaps_individually_better

    # Survivorship
    if price_df is not None:
        current_year = get_current_year()
        checks["No survivorship bias"] = all(
            t in price_df.columns
            and price_df[t].dropna().index.max() >= pd.Timestamp(f"{current_year}-01-01")
            for t in swapped_in_tickers
        )

    passed = sum(1 for v in checks.values() if v)
    logger.info("Scorecard: %d/%d checks passed", passed, len(checks))
    for name, result in checks.items():
        logger.debug("  %s: %s", name, "PASS" if result else "FAIL")
    return checks, passed
