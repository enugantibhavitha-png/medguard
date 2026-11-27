.PHONY: install data test eval run api all

install:
	pip install -r requirements.txt pytest

data:            ## build synthetic chart documents, then de-identify them
	python -m medguard.build_records
	python -m medguard.deid_pipeline

test:
	pytest -q

eval:            ## release gate: fails if any metric misses its threshold
	python -m evals.run_evals

run:             ## Gradio demo on http://localhost:7860
	python app.py

api:             ## REST API on http://localhost:8000/docs
	uvicorn medguard.api:app --port 8000

all: data test eval
