"""
FastAPI mock for model inference. Example usage:
uvicorn src.deploy_api_mock:app --reload --port 8000

POST /predict
{
  "sex": "M",
  "primary_diagnosis": "I10",
  "age": 65,
  "length_of_stay": 4,
  "lab_glucose": 110,
  "num_medications": 5,
  "num_prev_admissions": 2,
  "chronic_condition": 1
}
"""

import os
import joblib
import json
from fastapi import FastAPI
from pydantic import BaseModel, Field
import numpy as np

MODELS_DIR = "models"
META_PATH = os.path.join("data", "processed", "preprocessing_meta.json")

app = FastAPI(title="Readmission Risk API")

class PatientRecord(BaseModel):
    sex: str = Field(..., example="M")
    primary_diagnosis: str = Field(..., example="I10")
    age: int = Field(..., example=65)
    length_of_stay: int = Field(..., example=4)
    lab_glucose: float = Field(..., example=110.2)
    num_medications: int = Field(..., example=3)
    num_prev_admissions: int = Field(..., example=1)
    chronic_condition: int = Field(..., example=0)

def load_model_and_meta():
    model = joblib.load(os.path.join(MODELS_DIR, "model.pkl"))
    with open(META_PATH, "r") as f:
        meta = json.load(f)
    return model, meta

model, meta = None, None

@app.on_event("startup")
def startup_event():
    global model, meta
    model, meta = load_model_and_meta()

def build_feature_vector(rec: PatientRecord, meta):
    # Recreate columns: one-hot for cat features then numeric features in order
    cat_features = meta['cat_features']
    ohe_categories = meta['ohe_categories']
    num_features = meta['num_features']
    # Build categorical encodings
    cat_vec = []
    for i, feat in enumerate(cat_features):
        cats = ohe_categories[i]
        val = getattr(rec, feat)
        for c in cats:
            cat_vec.append(1 if c == val else 0)
    # Numeric vector (order must match preprocessing num_features)
    num_vec = [
        rec.age,
        rec.length_of_stay,
        rec.lab_glucose,
        rec.num_medications,
        rec.num_prev_admissions,
        rec.chronic_condition,
        1 if rec.num_prev_admissions > 1 else 0
    ]
    # Ensure ordering matches preprocessing_meta
    return np.array(cat_vec + num_vec).reshape(1, -1)

@app.post("/predict")
def predict(record: PatientRecord):
    x = build_feature_vector(record, meta)
    prob = model.predict_proba(x)[0,1]
    label = int(prob > 0.5)
    return {"readmit_probability": float(prob), "readmit_label": label}
