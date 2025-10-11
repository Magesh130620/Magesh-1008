SHELL := /bin/bash
.DEFAULT_GOAL := help
VENV=.venv
PY=$(VENV)/bin/python
PIP=$(VENV)/bin/pip

$(VENV)/bin/activate: requirements.txt
	python3 -m venv $(VENV)
	$(PIP) install -U pip wheel
	$(PIP) install -r requirements.txt

venv: $(VENV)/bin/activate ## Create venv and install deps

api: venv ## Run FastAPI service
	$(PY) -m uvicorn services.api.main:app --reload --host 0.0.0.0 --port 8000

dashboard: venv ## Run Streamlit
	$(VENV)/bin/streamlit run dashboard/app.py

train: venv ## Train baseline model
	$(PY) scripts/train_autoencoder.py --config config/baseline.yaml

federated: venv ## Run federated simulation
	$(PY) scripts/run_federated.py --config config/federated.yaml

stream: venv ## Run streaming/online detection demo
	$(PY) scripts/stream_demo.py --config config/online.yaml

fmt: ## Format code
	$(VENV)/bin/python -m pip install ruff black
	$(VENV)/bin/black aml_insider services dashboard scripts
	$(VENV)/bin/ruff check --fix aml_insider services dashboard scripts

help: ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' Makefile | awk -F':|##' '{printf "\033[36m%-15s\033[0m %s\n", $$1, $$3}'
