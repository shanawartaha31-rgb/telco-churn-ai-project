"""Loading and cleaning the IBM Telco Customer Churn dataset.

The same cleaning steps are used by the training script, the notebook and the demo,
so a customer entered in the demo is treated exactly like a row of the dataset.
"""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

TARGET = "Churn"
ID_COLUMN = "customerID"

# Numeric columns are scaled; every other input column is one-hot encoded.
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = CATEGORICAL_FEATURES[:4] + ["tenure"] + CATEGORICAL_FEATURES[4:] + ["MonthlyCharges", "TotalCharges"]

# Services that only exist for customers who have internet / phone service.
INTERNET_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning steps to a raw frame (with or without the Churn column)."""
    df = df.copy()
    if ID_COLUMN in df.columns:
        df = df.drop(columns=[ID_COLUMN])
    # TotalCharges is stored as text; 11 new customers (tenure 0) have a blank value.
    # Blanks become NaN here and are filled by the median imputer inside the model pipeline.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")
    if TARGET in df.columns and df[TARGET].dtype != "int64":
        df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    return df


def load_data(path: Path = DATA_PATH):
    """Return (X, y): cleaned features and the 0/1 churn target, duplicates removed."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found at {path}. See 'Dataset' in README.md.")
    df = clean(pd.read_csv(path)).drop_duplicates()
    return df[FEATURES], df[TARGET].astype(int)
