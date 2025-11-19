"""
Generate a synthetic EHR-like CSV for the hospital readmission case study.
Usage:
    python data/scripts/generate_synthetic_ehr.py --output ../../data/raw/synthetic_ehr.csv
"""

import argparse
import numpy as np
import pandas as pd
from datetime import timedelta, datetime

def generate(n=1000, seed=42):
    np.random.seed(seed)
    ids = np.arange(1, n+1)
    ages = np.random.randint(18, 95, size=n)
    sexes = np.random.choice(['M','F'], size=n)
    num_prev_adm = np.random.poisson(1.2, size=n)
    length_of_stay = np.random.randint(1, 15, size=n)
    chronic = np.random.choice([0,1], size=n, p=[0.6,0.4])
    lab_glucose = np.round(np.random.normal(100, 30, size=n),1)
    num_medications = np.random.randint(0, 10, size=n)
    primary_dx = np.random.choice(['I10','E11','J18','I50','Z51'], size=n)
    discharge_day = [ (datetime(2024,1,1) + timedelta(days=int(x))).date() for x in np.random.randint(0,365, size=n) ]
    # Simulate readmission within 30 days with moderate dependence on chronic, prev_adm, age
    logits = -3 + 0.02*ages + 0.8*chronic + 0.6*(num_prev_adm>1) + 0.05*length_of_stay
    probs = 1/(1+np.exp(-logits))
    readmit_30 = (np.random.rand(n) < probs).astype(int)

    df = pd.DataFrame({
        'patient_id': ids,
        'age': ages,
        'sex': sexes,
        'num_prev_admissions': num_prev_adm,
        'length_of_stay': length_of_stay,
        'chronic_condition': chronic,
        'lab_glucose': lab_glucose,
        'num_medications': num_medications,
        'primary_diagnosis': primary_dx,
        'discharge_date': discharge_day,
        'readmit_30': readmit_30
    })
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str, default='../../data/raw/synthetic_ehr.csv')
    args = parser.parse_args()
    df = generate(args.n, args.seed)
    df.to_csv(args.output, index=False)
    print(f"Saved synthetic dataset to {args.output} (n={args.n})")

if __name__ == "__main__":
    main()
