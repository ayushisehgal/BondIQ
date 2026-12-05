.PHONY: run down test backend-test frontend-build train benchmark bootstrap

PYTHON ?= python

run:
	docker compose up --build

down:
	docker compose down

bootstrap:
	PYTHONPATH=backend $(PYTHON) scripts/bootstrap_demo.py

test: backend-test frontend-build

backend-test:
	PYTHONPATH=backend pytest backend/tests -v

frontend-build:
	cd frontend && npm ci && npm run build

train:
	PYTHONPATH=backend $(PYTHON) scripts/generate_synthetic_data.py --observations 10500 --seed 42
	PYTHONPATH=backend $(PYTHON) scripts/train_spread_model.py

benchmark:
	PYTHONPATH=backend $(PYTHON) scripts/calibrate_uncertainty.py
	PYTHONPATH=backend $(PYTHON) scripts/run_full_benchmarks.py
