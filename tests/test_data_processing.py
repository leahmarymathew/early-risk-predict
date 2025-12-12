
from src.data_processing import load_data, preprocess
import pandas as pd

def test_preprocess_simple(tmp_path):
    df = pd.DataFrame({
        "student_id": [1,2,2],
        "a": [1, None, 3],
        "label": [0,1,1],
    })
    df.to_csv(tmp_path / "feat.csv", index=False)
    pd.DataFrame({"student_id": [1,2], "label": [0,1]}).to_csv(tmp_path / "lab.csv", index=False)
    df2 = load_data(tmp_path / "feat.csv", tmp_path / "lab.csv")
    out = preprocess(df2)
    assert "student_id" in out.columns
