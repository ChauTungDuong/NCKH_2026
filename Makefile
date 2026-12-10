PY ?= python

.PHONY: setup lint format test run server

setup:
	$(PY) -m pip install -e ".[dev,server]"
	git config core.hooksPath .githooks

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

test:
	$(PY) -m pytest -q

run:
	$(PY) run.py --source synthetic --max-frames 300 --no-server

server:
	$(PY) -m uvicorn server.app:app --reload
