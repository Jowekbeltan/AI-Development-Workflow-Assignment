import os
import joblib

def test_model_saved():
    assert os.path.exists("models/model.pkl")
    m = joblib.load("models/model.pkl")
    assert hasattr(m, "predict")
