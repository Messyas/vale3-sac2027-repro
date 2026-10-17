PYTHON ?= python
.PHONY: all build primary check test lint
all build primary supplementary exploratory distribution tables figures collect rebuild-live check:
	$(PYTHON) run.py $@
test:
	$(PYTHON) -m pytest -q
lint:
	$(PYTHON) -m ruff check .
