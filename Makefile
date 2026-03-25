# ============================================================
# Netflix Data Labeling Lab — Makefile
# Author: Anshuman Singh
# ============================================================

.PHONY: install test lint clean help

## Install project dependencies
install:
	pip install --upgrade pip
	pip install -r requirements.txt
	python -m nltk.downloader wordnet omw-1.4 punkt

## Run unit tests
test:
	python -m pytest tests/ -v --tb=short

## Lint source code
lint:
	python -m py_compile src/utils.py
	python -m py_compile src/config.py
	python -m py_compile src/data_validator.py

## Validate data files exist
validate-data:
	@echo "Checking required data files..."
	@test -f data/netflix_titles.csv && echo "✅ netflix_titles.csv" || echo "❌ netflix_titles.csv missing"
	@test -f data/netflix_labeled_family.csv && echo "✅ netflix_labeled_family.csv" || echo "❌ netflix_labeled_family.csv missing"
	@test -f data/netflix_augmented.csv && echo "✅ netflix_augmented.csv" || echo "❌ netflix_augmented.csv missing"

## Remove generated files and caches
clean:
	rm -rf __pycache__ src/__pycache__ tests/__pycache__
	rm -rf .pytest_cache .ipynb_checkpoints
	rm -rf outputs/pipeline.log
	find . -name "*.pyc" -delete

## Show available commands
help:
	@echo ""
	@echo "  Netflix Data Labeling Lab — Available Commands"
	@echo "  ──────────────────────────────────────────────"
	@echo "  make install          Install dependencies"
	@echo "  make test             Run unit tests"
	@echo "  make lint             Compile-check source modules"
	@echo "  make validate-data    Check data files exist"
	@echo "  make clean            Remove caches and temp files"
	@echo ""
