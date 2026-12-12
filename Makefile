.PHONY: data offline stream figures test api all

data:
	python scripts/download_data.py

offline:
	python -m experiments.run_offline

stream:
	python -m experiments.run_stream

figures:
	python -m experiments.make_figures

test:
	python -m pytest

api:
	uvicorn trafficstream.api:app --port 8000

all: data offline stream figures
