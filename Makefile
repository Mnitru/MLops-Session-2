.PHONY: help check-env install data lint format test train up down pull logs clean

PY ?= python
COMPOSE = docker compose

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

check-env: ## Check Python, Git, Docker, RAM and disk space
	$(PY) scripts/check_env.py

install: ## Install the project and dev tools, set up pre-commit
	$(PY) -m pip install -e ".[dev]"
	pre-commit install

data: ## Generate the full dataset into data/raw/ (not committed)
	$(PY) scripts/make_dataset.py --rows 10000 --out data/raw/credit.csv

lint: ## Run ruff (lint and format check)
	ruff check .
	ruff format --check .

format: ## Auto-fix and format the code with ruff
	ruff check --fix .
	ruff format .

test: ## Run the test suite
	pytest

train: ## Train the model (you create mlproject.train in Session 1)
	$(PY) -m mlproject.train

up: ## Start MLflow (profile: tracking)
	$(COMPOSE) --profile tracking up -d --build

down: ## Stop all services
	$(COMPOSE) --profile tracking --profile serving --profile monitoring down

pull: ## Pre-download and build all images (run the day before a session)
	$(COMPOSE) --profile tracking --profile serving --profile monitoring pull
	$(COMPOSE) --profile tracking build

logs: ## Follow the logs of running services
	$(COMPOSE) logs -f --tail=100

clean: ## Remove caches and build artifacts (keeps your data and volumes)
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info src/*.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
