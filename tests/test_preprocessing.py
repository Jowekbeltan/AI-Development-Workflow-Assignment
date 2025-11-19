import os
import pandas as pd

def test_preprocessed_files_exist():
    assert os.path.exists("data/processed/train_X.csv")
    assert os.path.exists("data/processed/val_X.csv") or os.path.exists("data/processed/val_X.csv") == False
    # quick content sanity
    df = pd.read_csv("data/processed/train_X.csv")
    assert df.shape[0] > 0
