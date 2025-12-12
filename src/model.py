
import joblib
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
import pandas as pd


class Model:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.base = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=seed)
        self.model = None


    def fit(self, X, y):
        # fit base estimator first
        self.base.fit(X, y)

        # choose a safe cv for calibration based on class counts
        y_ser = pd.Series(y)
        min_count = y_ser.value_counts().min()

        if min_count >= 3:
            cv = 3
        elif min_count >= 2:
            cv = 2
        else:
            # not enough samples to calibrate -> use the fitted base model directly
            self.model = self.base
            return

        calib = CalibratedClassifierCV(self.base, cv=cv)
        self.model = calib.fit(X, y)
# ...existing code...


    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def save(self, path: str):
        joblib.dump(self.model, path)

    def load(self, path: str):
        self.model = joblib.load(path)


