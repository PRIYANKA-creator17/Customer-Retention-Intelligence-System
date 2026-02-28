# =============================================================================
# Customer Retention Intelligence System — build automation
# =============================================================================

.PHONY: help install train test batch_score serve dashboard \
        docker-build docker-up docker-down clean lint

PYTHON ?= python

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

install: ## Install all dependencies
	$(PYTHON) -m pip install -r requirements.txt

# ---------------------------------------------------------------------------
# ML lifecycle
# ---------------------------------------------------------------------------

train: ## Run the full training pipeline (data gen + features + model + NLP + recommendations)
	$(PYTHON) scripts/train.py

train-fast: ## Train without NLP (faster, no GPU needed)
	$(PYTHON) scripts/train.py --skip-nlp

batch_score: ## Score all customers with the current model (no training)
	$(PYTHON) scripts/batch_inference.py

# ---------------------------------------------------------------------------
# Serving
# ---------------------------------------------------------------------------

serve: ## Start the FastAPI server (production mode, no reload)
	$(PYTHON) scripts/serve_api.py

serve-dev: ## Start the FastAPI server (dev mode with auto-reload)
	$(PYTHON) scripts/run_api.py

dashboard: ## Start the Streamlit dashboard
	$(PYTHON) -m streamlit run src/dashboard/app.py --server.port 8501

# ---------------------------------------------------------------------------
# Testing
# ---------------------------------------------------------------------------

test: ## Run all tests
	$(PYTHON) -m pytest tests/ -v --tb=short

test-cov: ## Run tests with coverage
	$(PYTHON) -m pytest tests/ -v --tb=short --cov=src --cov-report=term-missing

# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------

docker-build: ## Build Docker image
	docker compose build

docker-up: ## Start all services (pipeline → API → dashboard)
	docker compose up --build

docker-down: ## Stop all services
	docker compose down

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

lint: ## Lint with ruff (if installed)
	$(PYTHON) -m ruff check src/ tests/ scripts/

clean: ## Remove generated artifacts
	rm -rf data/raw data/processed data/models data/outputs logs mlruns
	rm -rf __pycache__ .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
