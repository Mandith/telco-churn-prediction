"""Data loading, cleaning and preprocessing shared by all scripts."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RANDOM_STATE = 42

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_clean_data(path=DATA_PATH):
    """Load the CSV and apply cleaning that does not depend on the split."""
    df = pd.read_csv(path)

    # customerID is a unique identifier, so it carries no predictive signal.
    df = df.drop(columns=["customerID"])

    # TotalCharges contains blank strings for customers with tenure 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # These customers have not been billed yet, so 0 is the logical value.
    df.loc[df["tenure"] == 0, "TotalCharges"] = 0
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Target: Yes -> 1, No -> 0
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def get_feature_types(X):
    categorical = [c for c in X.columns if c not in NUMERIC_COLS]
    return NUMERIC_COLS, categorical


def build_preprocessor(X):
    """Scale numeric features and one-hot encode categorical features.

    This object is placed inside each model Pipeline so it is fitted only on
    the training folds during cross-validation (prevents data leakage).
    """
    numeric, categorical = get_feature_types(X)
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), categorical),
        ]
    )


def split_data(df, test_size=0.2):
    """Stratified train/test split so both sets keep the same churn ratio."""
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
