
.PHONY: install test lint train explain

install:
	python -m venv .venv || true
	. .venv/bin/activate && pip install -r requirements.txt

test:
	. .venv/bin/activate && pytest -q

lint:
	. .venv/bin/activate && black --check .

train:
	python -m src.train --data data/early_features.csv --labels data/labels.csv --out models/xgb_model.joblib

explain:
	python -m src.explainability --model models/xgb_model.joblib --data data/early_features.csv --out explain/shap_summary.png
