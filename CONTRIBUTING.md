# Contributing

Thanks for your interest in contributing to `msi-stats`. Bug reports, questions, suggestions
and code changes are all welcome.

## Reporting issues

Please use the [GitHub issue tracker](https://github.com/alessiamontano30/msi-analysis/issues)
to report bugs or request features. When reporting a bug, include:

- The command you ran (or whether you used the double-click launchers) and the full error
  output.
- If you used `run-all` or the launchers, the `run_summary.txt` file from the results folder.
- Your operating system, Python version, `msi-stats` version (`pip show msi-stats`) and how
  you installed the package (`conda`, `pip`, or the installer script).
- Your configuration file (`msi_config.json`), if you used one.
- If possible, a minimal example that reproduces the problem. Synthetic data is fine; please
  don't attach real or unpublished MSI data to a public issue.

## Asking questions

For questions about using the package, please open a GitHub issue rather than emailing the
maintainer directly, so the answer is visible to other users with the same question.

## Contributing code

1. Fork the repository and create a branch for your change.
2. Set up a development environment. Conda is recommended, because it provides precompiled
   versions of the dependencies that can be hard to build with pip alone (for example
   `fastcluster` on Windows):
   ```bash
   conda env create -f environment.yml
   conda activate msi-stats
   pip install -e ".[dev]"
   ```
   Without conda, `pip install -e ".[dev]"` alone also works on most systems.
3. Run the test suite before opening a pull request. It uses small synthetic datasets and
   takes a few minutes:
   ```bash
   pytest tests/
   ```
   The same tests run automatically on Linux, macOS and Windows for every pull request.
4. Add a line describing your change to `CHANGELOG.md`, under `## [Unreleased]`.
5. Keep pull requests focused on a single change, and explain the motivation for it in the
   description. If a pull request fixes an issue, write `Fixes #<number>` in the description.

### Guidelines

- New analysis steps should follow the existing pattern: a module in `src/msi_stats/` with
  its own `main()`/argparse CLI, registered as a subcommand in `src/msi_stats/cli.py`, and
  covered by a test in `tests/`.
- Keep the statistical framing consistent with the rest of the package: pixels are not
  independent samples, so per-pixel and pseudobulk p- and q-values are reported as a
  descriptive ranking of analytes. Inferential results belong in the sample-level analysis
  (`msi-stats sample-level`), where each tissue is one observation.
- Tests must use synthetic data generated on the fly; do not add real MSI data to the
  repository.

## Releases

Releases are made by the maintainer. Each GitHub release is archived automatically on
Zenodo with its own DOI (see the Citing section of the README).
