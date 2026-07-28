#!/usr/bin/env python3
"""
Daily signal checker — should I be invested or in cash?

Signal: IF (SPY < 200 SMA) AND (VIX > 20) THEN EXIT to cash.
Returns "INVESTED" or "CASH" based on current market conditions.

Intended for GitHub Actions cron job or manual daily check.

Usage:
    python -m tools.signal_checker
    python -m tools.signal_checker --alert
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = PROJECT_ROOT / "data"
STATE_FILE = STATE_DIR / ".last_state.json"

MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 5


# ── Signal Logic ────────────────────────────────────────────────
def get_signal() -> dict[str, Any] | str:
    """Return signal dict with INVESTED/CASH based on current VIX and SPY.

    Returns:
        Dict with signal, spy_price, spy_sma200, vix, exit_triggered,
        spy_below_sma, vix_high keys. Returns error string on failure.
    """
    try:
        import yfinance as yf  # noqa: F811
    except ImportError:
        return "yfinance and pandas are required. Install with: pip install yfinance pandas"

    # Get SPY data with retry
    spy_df = _download_with_retry(yf.Ticker("SPY").history, period="1y")
    if spy_df is None or len(spy_df) < 200:
        return "Insufficient SPY data (need >= 200 days)"

    spy_price = float(spy_df["Close"].iloc[-1])
    spy_sma200 = float(spy_df["Close"].rolling(200).mean().iloc[-1])

    # Get VIX with retry
    vix_data = _download_with_retry(yf.download, "^VIX", period="5d", progress=False)
    if vix_data is None or len(vix_data) == 0:
        return "Unable to fetch VIX data"

    vix_price = vix_data["Close"].iloc[-1]
    if hasattr(vix_price, "iloc"):
        vix_price = vix_price.iloc[0]
    vix_price = float(vix_price)

    # Signal logic
    exit_signal = (spy_price < spy_sma200) and (vix_price > 20)

    logger.info(
        "Signal computed: SPY=%.2f (SMA200=%.2f), VIX=%.2f -> %s",
        spy_price,
        spy_sma200,
        vix_price,
        "CASH" if exit_signal else "INVESTED",
    )

    return {
        "signal": "CASH" if exit_signal else "INVESTED",
        "spy_price": round(spy_price, 2),
        "spy_sma200": round(spy_sma200, 2),
        "vix": round(vix_price, 2),
        "exit_triggered": exit_signal,
        "spy_below_sma": spy_price < spy_sma200,
        "vix_high": vix_price > 20,
    }


def _download_with_retry(
    download_fn: Any,
    *args: Any,
    retries: int = MAX_RETRIES,
    delay: float = RETRY_DELAY_SECONDS,
    **kwargs: Any,
) -> Any:
    """Execute a download function with retry logic.

    Args:
        download_fn: The callable to execute (e.g., yf.download or Ticker.history).
        *args: Positional arguments for the function.
        retries: Number of retry attempts.
        delay: Seconds to wait between retries.
        **kwargs: Keyword arguments for the function.

    Returns:
        Result of the download function, or None if all retries fail.
    """
    for attempt in range(retries):
        try:
            result = download_fn(*args, **kwargs)
            if result is not None and len(result) > 0:
                return result
            logger.warning("Empty result on attempt %d/%d", attempt + 1, retries)
        except Exception as e:
            logger.warning("Download failed on attempt %d/%d: %s", attempt + 1, retries, e)

        if attempt < retries - 1:
            logger.debug("Retrying in %d seconds...", delay)
            time.sleep(delay)

    logger.error("All %d download attempts failed", retries)
    return None


def load_last_state() -> dict[str, Any] | None:
    """Load the previous signal state from disk.

    Returns:
        Previous state dict, or None if no saved state exists.
    """
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Could not read state file: %s", e)
    return None


def save_state(state: dict[str, Any]) -> None:
    """Save the current signal state to disk.

    Args:
        state: State dictionary to persist.
    """
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(STATE_FILE, "w") as f:
            json.dump(state, f, indent=2)
    except OSError as e:
        logger.error("Could not save state: %s", e)


def main(alert: bool = False) -> None:
    """Run the signal checker.

    Args:
        alert: If True, print alert message when signal changes.
    """
    result = get_signal()

    if isinstance(result, str):
        logger.error("Could not determine signal: %s", result)
        print(f"ERROR: Could not determine signal. {result}")
        sys.exit(1)

    last = load_last_state()
    state_changed = last is None or last.get("signal") != result["signal"]

    if state_changed:
        logger.info(
            "Signal changed: %s -> %s",
            last.get("signal", "NONE") if last else "NONE",
            result["signal"],
        )
    else:
        logger.info("Signal unchanged: %s", result["signal"])

    # Print status
    print(
        f"{result['signal']}: SPY={result['spy_price']:.0f} "
        f"(SMA={result['spy_sma200']:.0f}) VIX={result['vix']:.1f}"
    )

    if state_changed and alert and last:
        print(f"ALERT: Signal changed from {last.get('signal', 'UNKNOWN')} to {result['signal']}")

    save_state(result)

    if state_changed:
        sys.exit(1)  # Non-zero exit = state changed (triggers CI alert)
    else:
        sys.exit(0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Daily market timing signal checker")
    parser.add_argument("--alert", action="store_true", help="Print alert if signal changed")
    args = parser.parse_args()
    main(args.alert)
