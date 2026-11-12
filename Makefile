.PHONY: setup models download ingest index serve ui test test-all lint typecheck eval eval-quick ablations report docker smoke clean

PY := uv run python
LLM_MODEL ?= qwen2.5:7b-instruct
VLM_MODEL ?= qwen2.5vl:3b

setup:  ## install python deps (+dev tools) and git hooks
	uv sync --extra dev
	uv run pre-commit install || true

models:  ## pull the local Ollama models (requires `ollama serve` running)
	ollama pull $(LLM_MODEL)
	ollama pull $(VLM_MODEL)

download:  ## fetch arXiv PDFs listed in corpus.yaml
	$(PY) scripts/download_corpus.py

ingest:  ## parse PDFs, caption figures, build all indices (incremental)
	$(PY) scripts/build_index.py

serve:  ## FastAPI on :8000
	uv run uvicorn scholarlens.api.app:app --host 0.0.0.0 --port 8000

ui:  ## Gradio UI on :7860 (talks to the API)
	$(PY) -m scholarlens.api.ui

test:  ## fast unit tests
	uv run pytest -m "not slow and not smoke"

test-all:
	uv run pytest

smoke:  ## end-to-end ingest + retrieval on generated fixture PDFs
	uv run pytest -m smoke

lint:
	uv run ruff check src tests scripts eval
	uv run ruff format --check src tests scripts eval

typecheck:
	uv run mypy

eval:  ## full evaluation: retrieval ablations + end-to-end agent run + report
	$(PY) scripts/run_eval.py --all
	$(PY) scripts/make_report.py

eval-quick:  ## 20-question sanity run
	$(PY) scripts/run_eval.py --system --limit 20 --tag quick

docker:
	docker build -f deploy/Dockerfile -t scholarlens:latest .

clean:
	rm -rf data/parsed data/index .pytest_cache .ruff_cache .mypy_cache
