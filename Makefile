.PHONY: install test lint backtest paper shadow replay api docker

install:
	python3 -m venv .venv
	. .venv/bin/activate && pip install -r requirements.txt && pip install -e .

test:
	. .venv/bin/activate && pytest -q

lint:
	. .venv/bin/activate && ruff check src tests

backtest:
	. .venv/bin/activate && python -m trading_agent.cli backtest

paper:
	. .venv/bin/activate && python -m trading_agent.cli paper

shadow:
	. .venv/bin/activate && python -m trading_agent.cli shadow

replay:
	. .venv/bin/activate && python -m trading_agent.cli replay

api:
	. .venv/bin/activate && uvicorn trading_agent.app:app --reload --port 8000

docker:
	docker compose up --build
