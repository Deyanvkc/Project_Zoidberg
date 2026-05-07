.PHONY: setup dev api web notebook

setup:
	./scripts/setup.sh

dev:
	./scripts/dev.sh

api:
	uv run --python .venv/bin/python uvicorn apps.api.main:app --reload --host 0.0.0.0 --port 8000

web:
	cd apps/web && npm run dev

notebook:
	uv run --python .venv/bin/python jupyter lab notebooks/
