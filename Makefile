.PHONY: setup run test eval data
setup:
	python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
run:
	.venv/bin/uvicorn runway_sentinel.api:app --reload --port 8000
test:
	.venv/bin/pytest -q
eval:
	.venv/bin/python -m runway_sentinel.evals --provider offline
data:
	.venv/bin/python -m runway_sentinel.sample_data
