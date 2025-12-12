
import argparse
import json
import os
from src.data_processing import load_data, preprocess, split
from src.model import Model
from sklearn.metrics import classification_report

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    df = load_data(args.data, args.labels)
    df = preprocess(df)
    X_train, X_test, y_train, y_test = split(df)

    m = Model()
    m.fit(X_train, y_train)
    probs = m.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    report = classification_report(y_test, preds, output_dict=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    m.save(args.out)

    os.makedirs("reports", exist_ok=True)
    with open("reports/classification_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("Training complete. Report saved.")

if __name__ == "__main__":
    main()
