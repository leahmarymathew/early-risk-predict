
#!/usr/bin/env bash
python -m src.train --data data/early_features.csv --labels data/labels.csv --out models/xgb_model.joblib
python -m src.explainability --model models/xgb_model.joblib --data data/early_features.csv --out explain/shap_summary.png
