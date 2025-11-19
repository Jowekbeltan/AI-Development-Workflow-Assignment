"""
Train script using XGBoost. Saves model to models/model.pkl and metadata to models/.
Usage:
    python src/train_model.py
"""

import os
import joblib
import json
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score, accuracy_score

PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

def load_data():
    X_train = pd.read_csv(os.path.join(PROCESSED_DIR, "train_X.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_DIR, "train_y.csv")).squeeze()
    X_val = pd.read_csv(os.path.join(PROCESSED_DIR, "val_X.csv"))
    y_val = pd.read_csv(os.path.join(PROCESSED_DIR, "val_y.csv")).squeeze()
    return X_train, y_train, X_val, y_val

def train_and_save():
    X_train, y_train, X_val, y_val = load_data()
    model = XGBClassifier(
        max_depth=4,
        n_estimators=100,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42,
        verbosity=0
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=10, verbose=False)

    # Evaluate
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:,1]
    metrics = {
        'precision': float(precision_score(y_val, y_pred)),
        'recall': float(recall_score(y_val, y_pred)),
        'roc_auc': float(roc_auc_score(y_val, y_proba)),
        'accuracy': float(accuracy_score(y_val, y_pred))
    }

    # Save model and metrics
    joblib.dump(model, os.path.join(MODELS_DIR, "model.pkl"))
    with open(os.path.join(MODELS_DIR, "model_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("Model trained and saved to models/model.pkl")
    print("Validation metrics:", metrics)

if __name__ == "__main__":
    train_and_save()
