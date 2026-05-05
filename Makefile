PYTHON ?= python
URLS ?= open_urls.txt
REGISTRY ?= crawler/source_registry.example.json

.PHONY: install test lint format ingest registry-validate discover-ingest fixture-score pipeline-check demo demo-pipeline crawl-demo crawl-demo-summary api report db-up db-down db-migrate db-smoke db-clear db-workflow db-api-workflow db-postgres-workflow db-report-workflow clean

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e .[dev]

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

format:
	$(PYTHON) -m ruff format .

ingest:
	$(PYTHON) -m cli.main ingest --urls-file $(URLS)

registry-validate:
	$(PYTHON) -m cli.main registry-validate --registry-file $(REGISTRY)

discover-ingest:
	$(PYTHON) -m cli.main discover-ingest --registry-file $(REGISTRY)

fixture-score:
	$(PYTHON) -m cli.main fixture-score --dataset datasets/demo/sample_contexts.jsonl

pipeline-check:
	$(PYTHON) -m cli.main pipeline-check --dataset datasets/demo/sample_contexts.jsonl --urls-file datasets/demo/crawl_urls.txt

demo:
	$(PYTHON) -m cli.main demo --dataset datasets/demo/sample_contexts.jsonl

demo-pipeline:
	$(PYTHON) -m cli.main demo-pipeline --dataset datasets/demo/sample_contexts.jsonl --urls-file datasets/demo/crawl_urls.txt

crawl-demo:
	$(PYTHON) -m cli.main crawl --urls-file datasets/demo/crawl_urls.txt

crawl-demo-summary:
	$(PYTHON) -m cli.main crawl-summary --urls-file datasets/demo/crawl_urls.txt

api:
	$(PYTHON) -m uvicorn api.main:app --reload

report:
	$(PYTHON) -m report.generate

db-up:
	docker compose -f infra/docker-compose.yml up -d db

db-migrate:
	$(PYTHON) -m alembic upgrade head

db-smoke:
	$(PYTHON) -m cli.main storage-smoke

db-clear:
	$(PYTHON) -m cli.main storage-clear --confirm-local-dev

db-workflow:
	$(PYTHON) -m cli.main storage-check
	$(PYTHON) -m cli.main storage-smoke
	$(PYTHON) -m cli.main storage-summary

db-api-workflow:
	$(PYTHON) -m cli.main storage-check
	$(PYTHON) -m cli.main storage-smoke
	$(PYTHON) -m cli.main api-smoke

db-postgres-workflow:
	docker compose -f infra/docker-compose.yml up -d db
	$(PYTHON) -m cli.main postgres-check
	$(PYTHON) -m cli.main postgres-live-check
	$(PYTHON) -m alembic upgrade head
	$(PYTHON) -m cli.main storage-check
	$(PYTHON) -m cli.main storage-smoke
	$(PYTHON) -m cli.main api-smoke

db-report-workflow:
	docker compose -f infra/docker-compose.yml up -d db
	$(PYTHON) -m cli.main postgres-check
	$(PYTHON) -m cli.main postgres-live-check
	$(PYTHON) -m alembic upgrade head
	$(PYTHON) -m cli.main storage-check
	$(PYTHON) -m cli.main storage-smoke
	$(PYTHON) -m cli.main report-smoke

db-down:
	docker compose -f infra/docker-compose.yml down

clean:
	$(PYTHON) -c "from pathlib import Path; import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['.pytest_cache', '.ruff_cache', 'build', 'dist', 'htmlcov']]; [shutil.rmtree(p, ignore_errors=True) for p in Path('.').glob('**/__pycache__')]; [shutil.rmtree(p, ignore_errors=True) for p in Path('.').glob('*.egg-info')]"
