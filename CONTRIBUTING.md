# Contributing to SpectraMap

## Reporting a problem

Open an issue and include the SpectraMap version (`spectramap-cli --version`), your Python version and operating system, the steps that lead to the problem, and a small input file that shows it, if you can share one.

## Working on the code

Install the package in editable mode with the test tools:

```bash
pip install -e ".[test]"
python -m pytest
```

The continuous-integration workflow also requires every statement of the package to be covered by a test:

```bash
python -m pytest --cov=spectramap --cov-report=term-missing:skip-covered --cov-fail-under=100
```

New behaviour comes with tests. Every Python file starts with the licence header that the other files carry; `tests/test_source_headers.py` fails when one is missing.

## Licence

By contributing you agree that your contribution is released under the GNU General Public License, version 3 or any later version, like the rest of the project.
