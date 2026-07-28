# Portfolio Toolkit

A Python framework for building and validating equal-weight stock portfolios with a market timing model.

## Features

- **Backtest engine** — quarterly rebalancing with Sharpe, Sortino, Calmar, CAGR, MaxDD
- **Timing model** — exit to cash when SPY < 200 SMA AND VIX > 20, re-enter when conditions clear
- **Swap optimization** — finds the best stock replacements through exhaustive combination testing
- **Validation** — walk-forward, block bootstrap, multiple testing correction
- **Signal checker** — daily GitHub Action: INVESTED or CASH?

## Quick Start

```bash
# Clone and install
git clone https://github.com/yourusername/portfolio-toolkit.git
cd portfolio-toolkit
pip install -r requirements.txt

# Copy and edit config
cp .env.example .env  # optional: set EODHD_API_KEY

# Run a backtest
python -m src.backtest AAPL MSFT GOOGL

# Find optimal stock swaps
# (edit DEFAULT_PORTFOLIO and SCREEN_FILES in analyses/find_best_swaps.py)
python -m analyses.find_best_swaps

# Daily signal check
python -m tools.signal_checker
```

## Development

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install

# Run tests
pytest tests/ -v

# Lint and format
ruff check .
ruff format .
```

## Configuration

Edit `portfolio.yaml` with your holdings and preferences:

```yaml
portfolio:
  name: "My Portfolio"
  holdings:
    - AAPL
    - MSFT
    - GOOGL

timing_model:
  cash_holding: "BIL"

data:
  cache_directory: "~/.hermes/cache/eodhd_prices"
```

Environment variables (optional, see `.env.example`):
- `PRICE_CACHE_DIR` — override the price cache directory
- `EODHD_API_KEY` — EODHD API key (if using API directly)

## File Structure

```
├── portfolio.yaml          # Your portfolio configuration
├── requirements.txt        # Python dependencies
├── LICENSE                 # MIT License
├── .env.example            # Environment variable template
├── src/
│   ├── __init__.py
│   ├── config.py           # YAML config loader, env var handling
│   ├── backtest.py         # Core engine: data loading, backtesting, timing model
│   └── validation.py       # Walk-forward, bootstrap, multiple testing correction
├── analyses/
│   ├── __init__.py
│   └── find_best_swaps.py  # Exhaustive swap search with walk-forward validation
├── tools/
│   ├── __init__.py
│   └── signal_checker.py   # Daily signal: INVESTED or CASH?
├── tests/
│   ├── conftest.py         # Shared fixtures
│   ├── test_backtest.py    # Backtest engine tests
│   ├── test_validation.py  # Validation framework tests
│   └── test_config.py      # Configuration loader tests
├── data/
│   └── .gitkeep
├── .github/
│   ├── dependabot.yml      # Automated dependency updates
│   └── workflows/
│       ├── ci.yml           # CI: lint + test on push/PR
│       └── signal-check.yml # Daily signal cron job
```

## How It Works

### Backtest Engine (`src/backtest.py`)

Loads price data from an EODHD CSV cache (or yfinance), filters out delisted and penny stocks, computes equal-weight portfolio returns, and optionally applies the timing model.

```python
from src.backtest import run_backtest

stats = run_backtest(["AAPL", "MSFT", "GOOGL"], use_timing=True)
```

### Timing Model

SPY < 200-day simple moving average AND VIX > 20 -> EXIT to cash (BIL or 0% return).
Re-enter when either condition clears. Historically ~86% time in market.

### Swap Optimization (`analyses/find_best_swaps.py`)

1. Parses Koyfin screener CSVs to build a candidate universe
2. Tests every candidate against every portfolio position
3. Validates each swap with walk-forward out-of-sample testing
4. Builds the optimal portfolio greedily, requiring each swap to pass walk-forward

### Validation (`src/validation.py`)

- **Walk-forward**: tests OOS improvement year by year
- **Bootstrap**: block-resamples daily returns to estimate P(improvement)
- **Multiple testing**: Bonferroni correction for number of combinations tested
- **Scorecard**: pass/fail checklist for portfolio improvement claims

### Signal Checker (`tools/signal_checker.py`)

Designed for GitHub Actions cron. Checks current VIX and SPY, prints INVESTED or CASH. Exits with code 1 when signal changes (triggers alert).

## Testing

```bash
pip install pytest
pytest tests/ -v
```

## Requirements

- Python 3.10+
- pandas, numpy, yfinance, scipy, pyyaml, python-dotenv
- EODHD API key (or yfinance access) for price data
- Koyfin account (for screener CSV exports — used in swap optimization)

## Methodology

The key insight from developing this toolkit: **greedy optimization misses global optima**. When testing stock swaps, pick the best single swap first, then the next best, etc. doesn't find the best combination. You must test combinations explicitly.

Other findings:
- High-volatility stocks are "rebalancing fuel" in equal-weight portfolios (Bernstein formula)
- 1/N equal-weight can't be reliably beaten with less than 250 years of data (DeMiguel et al. 2009)
- Quarterly rebalancing backtest is the correct methodology — portfolio-level metrics without rebalancing are invalid (Liu & Strong 2006)
- Filter out delisted stocks and penny stocks from candidates to avoid survivorship bias
- Walk-forward 8/8 + bootstrap P > 0.95 = strong validation
- The timing model is the biggest edge — it cuts drawdowns by 60%+

## License

MIT — see [LICENSE](LICENSE) for details.
