
import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(features_path: str, labels_path: str):
    X = pd.read_csv(features_path)
    y = pd.read_csv(labels_path)
    df = X.merge(y, on="student_id")
    return df

def preprocess(df: pd.DataFrame):
    df = df.drop_duplicates()
    df = df.fillna(df.median(numeric_only=True))
    return df

def split(df: pd.DataFrame, test_size=0.2, random_state=42):
    X = df.drop(columns=["student_id", "label"])
    y = df["label"]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def split(data_or_X, y=None, test_size=0.2, random_state=42, stratify=True):
    """
    Split accepts either:
      - split(X, y, ...)
      - split(df, ...) where df is a DataFrame containing a 'label' column
    """
    # handle DataFrame input where label column is present
    if y is None and isinstance(data_or_X, pd.DataFrame):
        df = data_or_X.copy()
        if "label" not in df.columns:
            raise ValueError("DataFrame passed to split must contain a 'label' column when y is not provided")
        y = df["label"]
        X = df.drop(columns=["label"])
    else:
        X = data_or_X

    # only stratify if every class has at least 2 members
    strat = None
    if stratify:
        y_ser = pd.Series(y)
        counts = y_ser.value_counts()
        if counts.min() >= 2:
            strat = y
        else:
            strat = None

    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=strat)
# ...existing code...