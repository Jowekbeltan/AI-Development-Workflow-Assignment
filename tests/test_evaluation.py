import os
import json

def test_eval_report():
    path = "docs/evaluation_report.json"
    assert os.path.exists(path)
    with open(path) as f:
        jm = json.load(f)
    assert "precision" in jm and "recall" in jm
