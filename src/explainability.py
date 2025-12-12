import argparse
import os
import warnings
import pandas as pd
import numpy as np

# restore removed numpy aliases used by older libraries
if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "bool"):
    np.bool = bool

# suppress the numpy alias DeprecationWarning from third-party libs
warnings.filterwarnings("ignore", category=DeprecationWarning, message=r".*np\.(int|bool).*")

import shap
import matplotlib

# set non-interactive backend before importing pyplot
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.model import Model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    print("Loading data:", args.data)
    df = pd.read_csv(args.data)
    X = df.drop(columns=["student_id"]) if "student_id" in df.columns else df

    print("Loading model:", args.model)
    m = Model()
    m.load(args.model)

    # Align features to what the model expects (add missing cols with zeros, drop extras)
    expected = None
    if hasattr(m.model, "feature_names_in_"):
        expected = list(m.model.feature_names_in_)
    else:
        try:
            booster = m.model.get_booster()
            expected = list(booster.feature_names) if booster.feature_names is not None else None
        except Exception:
            expected = None

    if expected is not None:
        curr = list(X.columns)
        if curr != expected:
            print("Aligning input features to model expectation")
            print(" expected:", expected)
            print(" got     :", curr)
            for c in expected:
                if c not in X.columns:
                    X[c] = 0
            X = X[expected]
            print("Post-align columns:", list(X.columns))

    # debug: confirm model works on a small batch
    try:
        if hasattr(m.model, "predict_proba"):
            preds = m.model.predict_proba(X.head(2))
        else:
            preds = m.model.predict(X.head(2))
        print("Model inference OK, sample output shape:", getattr(preds, "shape", type(preds)))
    except Exception as e:
        print("Model inference FAILED:", e)

    # choose explainer
    try:
        if hasattr(m.model, "get_booster") or m.model.__class__.__name__.lower().startswith("xgb"):
            explainer = shap.TreeExplainer(m.model)
        elif hasattr(m.model, "predict_proba"):
            explainer = shap.Explainer(lambda data: m.model.predict_proba(data), X)
        else:
            explainer = shap.Explainer(lambda data: m.model.predict(data), X)

        print("Computing SHAP values (this may take a moment)...")
        shap_values = explainer(X)
        try:
            print("shap_values type:", type(shap_values))
            if hasattr(shap_values, "values"):
                print("shap_values.values shape:", np.asarray(shap_values.values).shape)
        except Exception:
            pass

    except Exception as e:
        print("Failed to create explainer or compute SHAP values:", e)
        raise

    outpath = os.path.abspath(args.out)
    outdir = os.path.dirname(outpath)
    os.makedirs(outdir, exist_ok=True)

    try:
        shap.plots.beeswarm(shap_values, show=False)
        plt.tight_layout()
        plt.savefig(outpath)
        plt.close()
        print("Saved SHAP plot to", outpath)
    except Exception as e:
        print("beeswarm failed, falling back to bar plot:", e)
        try:
            vals = np.abs(shap_values.values).mean(axis=0)
            feat_names = X.columns if hasattr(X, "columns") else [f"f{i}" for i in range(len(vals))]
            plt.figure(figsize=(6, max(4, len(vals) * 0.4)))
            plt.barh(feat_names, vals)
            plt.tight_layout()
            plt.savefig(outpath)
            plt.close()
            print("Saved fallback SHAP summary to", outpath)
        except Exception as ee:
            print("Fallback plotting also failed:", ee)
            raise


if __name__ == "__main__":
    main()