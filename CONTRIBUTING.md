# Contributing to SpecDecode

Thank you for your interest in contributing to SpecDecode! 🎉

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/SpecDecode.git`
3. Install dev dependencies: `pip install -e ".[dev]"`
4. Run tests: `pytest tests/ -v`

## Development Guidelines

### Code Style
- Follow PEP 8 conventions
- Use `ruff` for linting: `ruff check src/`
- Maximum line length: 100 characters

### Commit Messages
Follow the Angular commit convention:
- `feat:` New features
- `fix:` Bug fixes
- `docs:` Documentation updates
- `refactor:` Code refactoring
- `test:` Test additions/changes
- `chore:` Maintenance tasks

### Adding New Strategies

1. Create a new class inheriting from `DraftStrategy` in `src/specdecode/strategies.py`
2. Implement the `generate_draft()` method
3. Register in the `create_strategy()` factory function
4. Add tests in `tests/test_strategies.py`

### Adding New Verifiers

1. Create a new class inheriting from `Verifier` in `src/specdecode/verifier.py`
2. Implement the `verify()` method
3. Register in the `create_verifier()` factory function
4. Add tests in `tests/test_verifier.py`

## Pull Request Process

1. Ensure all tests pass: `pytest tests/ -v`
2. Update documentation if needed
3. Submit PR with a clear description

## Reporting Issues

Please use GitHub Issues to report bugs or request features.
