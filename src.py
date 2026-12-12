from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    RocCurveDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Ecommerce_Purchase_Prediction_DataSet.csv"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
MODEL_PATH = ARTIFACTS / "purchase_prediction_pipeline.joblib"
METRICS_PATH = ARTIFACTS / "metrics.json"
FEATURES_PATH = ARTIFACTS / "feature_columns.json"

TARGET = "Purchase"
ID_COLUMNS = ["Customer_ID"]

class IQRCapper(BaseEstimator, TransformerMixin):
    """Caps numerical outliers at training-set IQR fences."""
    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.q1_ = np.nanpercentile(arr, 25, axis=0)
        self.q3_ = np.nanpercentile(arr, 75, axis=0)
        iqr = self.q3_ - self.q1_
        self.lower_ = self.q1_ - 1.5 * iqr
        self.upper_ = self.q3_ + 1.5 * iqr
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_, self.upper_)

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)

def get_feature_columns(df):
    return [c for c in df.columns if c not in ID_COLUMNS + [TARGET]]

def build_pipeline(X):
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("outlier_capper", IQRCapper()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessing = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])
    return Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42))
    ])

def train_and_evaluate(force=False):
    ARTIFACTS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    if MODEL_PATH.exists() and METRICS_PATH.exists() and not force:
        with open(METRICS_PATH, encoding="utf-8") as f:
            return joblib.load(MODEL_PATH), json.load(f)

    df = load_data()
    if TARGET not in df.columns:
        raise ValueError("The dataset must contain a 'Purchase' target column.")
    if df[TARGET].isna().any():
        raise ValueError("Purchase target contains missing values. Please inspect the dataset.")
    if set(df[TARGET].unique()) - {0, 1}:
        raise ValueError("Purchase must contain binary labels 0 and 1.")

    X = df.drop(columns=[TARGET] + [c for c in ID_COLUMNS if c in df.columns])
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = build_pipeline(X_train)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "test_records": int(len(y_test)),
        "train_records": int(len(y_train)),
        "total_records": int(len(df)),
        "purchase_count": int((y == 1).sum()),
        "no_purchase_count": int((y == 0).sum()),
        "target": TARGET,
        "algorithm": "Logistic Regression"
    }

    joblib.dump(model, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    with open(FEATURES_PATH, "w", encoding="utf-8") as f:
        json.dump(list(X.columns), f, indent=4)

    # Store test predictions for reproducible evaluation screens.
    evaluation = X_test.copy()
    evaluation["Actual_Purchase"] = y_test.values
    evaluation["Predicted_Purchase"] = predictions
    evaluation["Purchase_Probability"] = probabilities
    evaluation.to_csv(REPORTS / "test_set_predictions.csv", index=False)

    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Purchase", "Purchase"],
                yticklabels=["No Purchase", "Purchase"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(REPORTS / "confusion_matrix.png", dpi=160)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    RocCurveDisplay.from_predictions(y_test, probabilities, ax=ax)
    ax.set_title("ROC Curve - Logistic Regression")
    fig.tight_layout()
    fig.savefig(REPORTS / "roc_curve.png", dpi=160)
    plt.close(fig)

    report = classification_report(
        y_test, predictions,
        target_names=["No Purchase", "Purchase"],
        output_dict=True, zero_division=0
    )
    with open(REPORTS / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    return model, metrics

def predict_one(model, customer_data):
    row = pd.DataFrame([customer_data])
    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0, 1])
    return prediction, probability
