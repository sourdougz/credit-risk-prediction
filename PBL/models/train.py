"""
Model Training & Benchmarking Pipeline
Trains Logistic Regression, Random Forest, and XGBoost models.
Evaluates AUC-ROC, F1-Score, Precision, Recall, and Confusion Matrices.
Saves model artifacts and performance metrics for the multi-agent system.
"""

import json
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import (
    METRICS_PATH,
    MODEL_FEATURES,
    RAW_DATA_PATH,
    SAVED_MODELS_DIR,
    TARGET_COLUMN,
)
from src.agents.data_agent import DataAgent


def prepare_training_dataset(df: pd.DataFrame) -> (pd.DataFrame, pd.Series):
    """
    Applies the DataAgent's feature engineering logic systematically across all rows.
    """
    data_agent = DataAgent()
    engineered_rows = []

    print("Running feature engineering across dataset...")
    # Convert dataframe rows to engineered feature dicts
    for idx, row in df.iterrows():
        row_dict = row.to_dict()
        feat_df = data_agent.engineer_features(row_dict)
        engineered_rows.append(feat_df.iloc[0])

    X = pd.DataFrame(engineered_rows)[MODEL_FEATURES]
    y = df[TARGET_COLUMN].astype(int)
    return X, y


def train_and_evaluate():
    print(f"Loading raw dataset from {RAW_DATA_PATH}...")
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw data file not found at {RAW_DATA_PATH}. Run generate_dataset.py first.")

    raw_df = pd.read_csv(RAW_DATA_PATH)
    print(f"Dataset shape: {raw_df.shape}")

    X, y = prepare_training_dataset(raw_df)
    print(f"Engineered feature matrix shape: {X.shape}")

    # Train-test split (80% train, 20% test stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Feature scaling for linear models
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Model 1: Logistic Regression
    print("\n--- Training Model 1: Logistic Regression ---")
    log_reg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    log_reg.fit(X_train_scaled, y_train)
    y_pred_lr = log_reg.predict(X_test_scaled)
    y_prob_lr = log_reg.predict_proba(X_test_scaled)[:, 1]

    # Model 2: Random Forest Classifier
    print("--- Training Model 2: Random Forest ---")
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_split=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    y_prob_rf = rf.predict_proba(X_test)[:, 1]

    # Model 3: XGBoost Classifier
    print("--- Training Model 3: XGBoost ---")
    pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
    xgb = XGBClassifier(
        n_estimators=180,
        max_depth=5,
        learning_rate=0.07,
        scale_pos_weight=pos_weight,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )
    xgb.fit(X_train, y_train)
    y_pred_xgb = xgb.predict(X_test)
    y_prob_xgb = xgb.predict_proba(X_test)[:, 1]

    # Compute Metrics Function
    def calculate_metrics(y_true, y_pred, y_prob):
        cm = confusion_matrix(y_true, y_pred).tolist()
        return {
            "auc_roc": round(float(roc_auc_score(y_true, y_prob)), 4),
            "f1_score": round(float(f1_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred)), 4),
            "recall": round(float(recall_score(y_true, y_pred)), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "confusion_matrix": {
                "tn": int(cm[0][0]),
                "fp": int(cm[0][1]),
                "fn": int(cm[1][0]),
                "tp": int(cm[1][1]),
            }
        }

    metrics = {
        "logistic_regression": calculate_metrics(y_test, y_pred_lr, y_prob_lr),
        "random_forest": calculate_metrics(y_test, y_pred_rf, y_prob_rf),
        "xgboost": calculate_metrics(y_test, y_pred_xgb, y_prob_xgb),
    }

    print("\n================== BENCHMARK RESULTS ==================")
    for model_name, m in metrics.items():
        print(f"Model: {model_name.upper()}")
        print(f"  AUC-ROC   : {m['auc_roc']:.4f}")
        print(f"  F1-Score  : {m['f1_score']:.4f}")
        print(f"  Precision : {m['precision']:.4f}")
        print(f"  Recall    : {m['recall']:.4f}")
        print(f"  Accuracy  : {m['accuracy']:.4f}")
        print(f"  Confusion Matrix : {m['confusion_matrix']}")
        print("-------------------------------------------------------")

    # Feature importances for XGBoost
    feature_importance = dict(zip(MODEL_FEATURES, [round(float(v), 5) for v in xgb.feature_importances_]))
    sorted_importances = dict(sorted(feature_importance.items(), key=lambda item: item[1], reverse=True))

    metrics["feature_importances_xgb"] = sorted_importances
    metrics["best_model"] = "xgboost" if metrics["xgboost"]["auc_roc"] >= metrics["random_forest"]["auc_roc"] else "random_forest"
    metrics["test_samples_count"] = len(y_test)
    metrics["train_samples_count"] = len(y_train)

    # Save artifacts
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, SAVED_MODELS_DIR / "scaler.joblib")
    joblib.dump(log_reg, SAVED_MODELS_DIR / "logistic_regression.joblib")
    joblib.dump(rf, SAVED_MODELS_DIR / "random_forest.joblib")
    joblib.dump(xgb, SAVED_MODELS_DIR / "xgboost.joblib")

    # Primary model symlink/copy
    primary_model = xgb if metrics["best_model"] == "xgboost" else rf
    joblib.dump(primary_model, SAVED_MODELS_DIR / "primary_model.joblib")

    # Save SHAP background reference sample (100 rows for fast SHAP calculations)
    shap_background = X_train.sample(n=min(100, len(X_train)), random_state=42)
    joblib.dump(shap_background, SAVED_MODELS_DIR / "shap_background.joblib")

    # Save feature names list
    joblib.dump(MODEL_FEATURES, SAVED_MODELS_DIR / "feature_names.joblib")

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"\nAll models and metrics successfully saved to {SAVED_MODELS_DIR} and {METRICS_PATH}!")


if __name__ == "__main__":
    train_and_evaluate()
