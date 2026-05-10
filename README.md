
# Early Risk Prediction

Predict academically at-risk students from early-semester signals (attendance, quizzes, submissions), then generate SHAP-based explanations.

## Repository structure

- `src/data_processing.py`  
  Loads feature/label CSVs, merges on `student_id`, removes duplicates, fills numeric missing values, and provides train/test split helpers.
- `src/model.py`  
  Defines a `Model` wrapper around `XGBClassifier` with optional probability calibration (`CalibratedClassifierCV`) based on class counts.
- `src/train.py`  
  Trains the model, saves it to `--out`, and writes `reports/classification_report.json`.
- `src/explainability.py`  
  Loads a trained model, aligns feature columns when needed, computes SHAP values, and saves a summary plot.
- `tests/test_data_processing.py`  
  Basic preprocessing/data-loading test.
- `examples/run_example.sh`  
  End-to-end example for training and explanation generation.
- `.github/workflows/ci.yml`  
  CI installs dependencies and runs `pytest`.

## Requirements

Dependencies are pinned in `requirements.txt` (notably `xgboost`, `scikit-learn`, `pandas`, `shap`, `pytest`, `black`, `mypy`).

## Quick start

```bash
git clone <your-repo-url>
cd early-risk-predict
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Prepare:
- `data/early_features.csv`
- `data/labels.csv` (must include `student_id` and `label`)

Train:
```bash
python -m src.train --data data/early_features.csv --labels data/labels.csv --out models/xgb_model.joblib
```

Generate SHAP summary:
```bash
python -m src.explainability --model models/xgb_model.joblib --data data/early_features.csv --out explain/shap_summary.png
```

## Makefile commands

```bash
make install   # create .venv and install requirements
make lint      # black --check .
make test      # pytest -q
make train     # train script shortcut
make explain   # explainability script shortcut
```

## Notes

- Generated artifacts are ignored by git: `data/`, `models/`, `explain/`, `reports/`.
- CI workflow uses Python 3.10.
