# Contributing to Portfolio Toolkit

Thank you for your interest in contributing! This document outlines how to get started.

## Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/yourusername/portfolio-toolkit.git
   cd portfolio-toolkit
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   pip install -e ".[dev]"
   ```

3. Install pre-commit hooks:
   ```bash
   pre-commit install
   ```

## Code Style

- Python 3.10+ with type hints on all public functions
- Formatted and linted with [Ruff](https://github.com/astral-sh/ruff)
- Run `ruff check .` and `ruff format .` before committing
- Line length: 100 characters (flexible for readability)

## Testing

Run the test suite before submitting changes:

```bash
pytest tests/ -v
```

Ensure coverage stays above 70%:

```bash
pytest tests/ --cov=src --cov-report=term-missing
```

## Submitting Changes

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Make your changes with clear, atomic commits
3. Run tests and lint: `pytest tests/ -v && ruff check .`
4. Push and open a pull request against `main`
5. Describe your changes in the PR description

## Reporting Issues

- Use GitHub Issues for bug reports and feature requests
- Include reproduction steps, expected behavior, and actual behavior
- Include your Python version and OS

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
