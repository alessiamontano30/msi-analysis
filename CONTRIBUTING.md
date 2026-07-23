# Contributing

Thanks for your interest in contributing to `msi-stats`.

## Reporting issues

Please use the [GitHub issue tracker](https://github.com/alessiamontano30/msi-analysis/issues)
to report bugs or request features. When reporting a bug, include:

- The command you ran and the full error output.
- Your Python version and how you installed the package (`conda`/`pip`).
- If possible, a minimal example that reproduces the problem (synthetic data is fine — please
  don't attach real/unpublished MSI data to a public issue).

## Contributing code

1. Fork the repository and create a branch for your change.
2. Install the package in editable mode with the development extras:
   ```bash
   pip install -e ".[dev,gui]"
   ```
3. Run the test suite before opening a pull request:
   ```bash
   pytest tests/
   ```
4. Keep pull requests focused on a single change, and describe the motivation for the change
   in the description.
5. New analysis steps should follow the existing pattern: a module in `src/msi_stats/` with
   its own `main()`/argparse CLI, registered as a subcommand in `src/msi_stats/cli.py`, and
   covered by a test in `tests/`.

## Getting help

For questions about using the package, please open a GitHub issue rather than emailing the
maintainer directly, so the answer is visible to other users with the same question.
