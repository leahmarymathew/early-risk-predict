
# Early Risk Prediction System

Predicts academically at-risk students using early-semester features (attendance, quizzes, submissions).

**Highlights**

- Model: XGBoost classifier calibrated for better probability estimates.
- Metrics: Focus on recall for the at-risk class (target recall: 90%+).
- Explainability: SHAP values to provide instructor-facing explanations.
- Code: modular Python package (`src/`) with train/predict/explain pipelines, CI, and tests.

## Quick start

1. Clone repository
```bash
git clone <your-repo-url>
cd early-risk-prediction
```

2. Create virtual environment and install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. Prepare data
- `data/early_features.csv`
- `data/labels.csv`

4. Train
```bash
python -m src.train --data data/early_features.csv --labels data/labels.csv --out models/xgb_model.joblib
```

5. Explain
```bash
python -m src.explainability --model models/xgb_model.joblib --data data/early_features.csv --out explain/shap_summary.png
```
