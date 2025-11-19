"""
Load the saved model and evaluate on the test set. Prints metrics and saves a simple report.
"""

import os
import json
import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score, accuracy_score

MODELS_DIR = "models"
PROCESSED_DIR = os.path.join("data", "processed")
REPORTS_DIR = "docs"
os.makedirs(REPORTS_DIR, exist_ok=True)

def load_resources():
    model = joblib.load(os.path.join(MODELS_DIR, "model.pkl"))
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "test_X.csv"))
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "test_y.csv")).squeeze()
    return model, X_test, y_test

def run_eval():
    model, X_test, y_test = load_resources()
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1]
    cm = confusion_matrix(y_test, y_pred)
    metrics = {
        'confusion_matrix': cm.tolist(),
        'precision': float(precision_score(y_test, y_pred)),
        'recall': float(recall_score(y_test, y_pred)),
        'roc_auc': float(roc_auc_score(y_test, y_proba)),
        'accuracy': float(accuracy_score(y_test, y_pred))
    }
    with open(os.path.join(REPORTS_DIR, "evaluation_report.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("Evaluation complete. Metrics:")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    run_eval()
