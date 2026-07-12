# Blessed developer commands. `make setup` once, then `make test`.
# CABT battles still run in Docker (see README): the game engine binary is
# Linux-only and lives in the pokemon-cabt-dev image.

PYTHON ?= python3
VENV := .venv

.PHONY: setup test check-bundle

setup:
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -e ".[dev]"

test:
	$(VENV)/bin/python -m pytest tests/

check-bundle:
	$(VENV)/bin/python scripts/build_kaggle_submission.py --check
