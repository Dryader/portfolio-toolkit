# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-07-28

### Added
- Core backtest engine with quarterly rebalancing and equal-weight portfolios
- Timing model: exit to cash when SPY < 200 SMA AND VIX > 20
- Swap optimization with exhaustive combination testing and walk-forward validation
- Validation framework: walk-forward, block bootstrap, multiple testing correction
- Daily signal checker with GitHub Actions cron integration
- YAML-based portfolio configuration with environment variable overrides
- Comprehensive test suite for backtest, validation, and config modules
- CI/CD pipeline with linting (Ruff) and testing across Python 3.10-3.12
- Pre-commit hooks for code quality
- Dependabot configuration for automated dependency updates
