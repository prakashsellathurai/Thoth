.PHONY: install lint test run-api es-up es-down clean

install:
	poetry install

lint:
	poetry run ruff check src/ tests/
	poetry run pyright src/

test:
	poetry run pytest -v

run-api:
	poetry run uvicorn thoth.main:app --reload --host 0.0.0.0 --port 8000

es-up:
	docker-compose up -d elasticsearch

es-down:
	docker-compose down

clean:
	rm -rf .venv/ __pycache__/ .pytest_cache/ .ruff_cache/ dist/ build/
