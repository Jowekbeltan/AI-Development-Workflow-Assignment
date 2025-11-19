"""
Preprocessing script for hospital readmission dataset.

Produces:
- data/processed/train.csv
- data/processed/val.csv
- data/processed/test.csv
- data/processed/feature_columns.json
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

RAW = os.path.join("data", "raw", "synthetic_ehr.csv")
PROCESSED_DIR = os.path.join("data", "processed")

os.makedirs(PROCESSED_DIR, exist_ok=True)

def load_data(path=RAW):
    return pd.read_csv(path, parse_dates=['discharge_date'])

def preprocess(df):
    # 1. Basic cleaning
    df = df.copy()
    # Remove duplicates
    df = df.drop_duplicates(subset=['patient_id','discharge_date'])
    # Basic feature engineering
    df['has_chronic'] = df['chronic_condition'].astype(int)
    df['recent_admissions_flag'] = (df['num_prev_admissions'] > 1).astype(int)

    # Select features
    cat_features = ['sex','primary_diagnosis']
    num_features = ['age','length_of_stay','lab_glucose','num_medications',
                    'num_prev_admissions','has_chronic','recent_admissions_flag']
    target = 'readmit_30'

    X = df[cat_features + num_features]
    y = df[target]

    # Impute numerical
    num_imputer = SimpleImputer(strategy='median')
    X_num = num_imputer.fit_transform(X[num_features])

    # Scale numerical
    scaler = StandardScaler()
    X_num = scaler.fit_transform(X_num)

    # One-hot encode categorical
    ohe = OneHotEncoder(sparse=False, handle_unknown='ignore')
    X_cat = ohe.fit_transform(X[cat_features])

    # Combine
    X_proc = np.hstack([X_cat, X_num])

    # Save preprocessing artifacts
    artifacts = {
        'num_features': num_features,
        'cat_features': cat_features,
        'ohe_categories': [list(arr) for arr in ohe.categories_]
    }
    with open(os.path.join(PROCESSED_DIR, 'preprocessing_meta.json'), 'w') as f:
        json.dump(artifacts, f, indent=2)

    # Build DataFrame
    cat_cols = []
    for i, feat in enumerate(cat_features):
        cat_cols += [f"{feat}__{val}" for val in ohe.categories_[i]]
    all_cols = cat_cols + num_features
    X_df = pd.DataFrame(X_proc, columns=all_cols)

    return X_df, y.reset_index(drop=True)

def split_and_save(X_df, y):
    X_train, X_temp, y_train, y_temp = train_test_split(X_df, y, test_size=0.30, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    X_train.to_csv(os.path.join(PROCESSED_DIR, "train_X.csv"), index=False)
    X_val.to_csv(os.path.join(PROCESSED_DIR, "val_X.csv"), index=False)
    X_test.to_csv(os.path.join(PROCESSED_DIR, "test_X.csv"), index=False)

    y_train.to_csv(os.path.join(PROCESSED_DIR, "train_y.csv"), index=False)
    y_val.to_csv(os.path.join(PROCESSED_DIR, "val_y.csv"), index=False)
    y_test.to_csv(os.path.join(PROCESSED_DIR, "test_y.csv"), index=False)

def main():
    df = load_data()
    X_df, y = preprocess(df)
    split_and_save(X_df, y)
    print("Preprocessing complete. Processed files saved in data/processed/")

if __name__ == "__main__":
    main()
