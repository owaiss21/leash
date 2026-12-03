# leash - developer entry points. Run `make help` for the list.
#
# TORCH selects the torch wheel flavour: cu128 (default, NVIDIA GPU) or cpu.
TORCH ?= cu128
CONFIG ?= configs/leash.yaml
EXPERIMENT ?= configs/experiment.yaml
UV_RUN := uv run --no-sync

.DEFAULT_GOAL := help
.PHONY: help setup lint format typecheck test test-gpu models traces train eval pipeline report \
        dashboard demo smoke docker changelog assets clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-11s\033[0m %s\n", $$1, $$2}'

setup: ## Create the venv with dev tools (TORCH=cu128|cpu) and install pre-commit hooks
	uv sync --extra $(TORCH)
	$(UV_RUN) pre-commit install

lint: ## Ruff lint + format check
	$(UV_RUN) ruff check .
	$(UV_RUN) ruff format --check .

format: ## Auto-format and fix lint
	$(UV_RUN) ruff format .
	$(UV_RUN) ruff check --fix .

typecheck: ## mypy --strict
	$(UV_RUN) mypy

test: ## Unit + integration tests (CPU, fake LLM) with coverage gate
	$(UV_RUN) pytest --cov --cov-report=term-missing

test-gpu: ## Tests that need a GPU and a running Ollama
	$(UV_RUN) pytest -m gpu -o addopts="-ra --strict-markers"

models: ## Pull Ollama models, cache the embedding model, verify tool calling
	bash scripts/setup_models.sh

traces: ## Generate the labelled trace dataset (resumable)
	$(UV_RUN) leash traces --experiment $(EXPERIMENT)

train: ## Train IsolationForest + GRU on the train split, pick thresholds on val
	$(UV_RUN) leash train --experiment $(EXPERIMENT)

eval: ## Replay test traces through every detector and write results/ + README table
	$(UV_RUN) leash eval --experiment $(EXPERIMENT)

pipeline: ## traces -> retry -> train -> eval; resumable, skips finished stages
	EXPERIMENT=$(EXPERIMENT) scripts/pipeline.sh

report: ## Rebuild results/ markdown, plots and README table from results/metrics.json
	$(UV_RUN) python -m experiments.report

smoke: ## Fast end-to-end pipeline on a tiny scripted dataset (no GPU, no Ollama)
	$(UV_RUN) leash traces --experiment $(EXPERIMENT) --smoke
	$(UV_RUN) leash train --experiment $(EXPERIMENT) --smoke
	$(UV_RUN) leash eval --experiment $(EXPERIMENT) --smoke

dashboard: ## Launch the Streamlit dashboard
	$(UV_RUN) leash dashboard --config $(CONFIG)

demo: ## Scripted live demo: benign run, then an injected run that gets killed
	bash scripts/demo.sh

docker: ## Build the container image
	docker compose build

assets: ## Render docs/assets/demo.gif and workflow.png (workflow walkthrough)
	$(UV_RUN) python scripts/make_workflow_gif.py

changelog: ## Regenerate CHANGELOG.md from the Conventional Commit history
	$(UV_RUN) python scripts/changelog.py

clean: ## Remove caches (keeps data/, artifacts/ and results/)
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
