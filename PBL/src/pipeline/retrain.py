"""
Continuous Improvement & Controlled Retraining Pipeline
Implements institutional governance gates to validate and approve new model releases
based on new loan performance records without blind deployment.
"""

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, Optional
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.agents.data_agent import DataAgent
from src.config import (
    METRICS_PATH,
    MODEL_FEATURES,
    RAW_DATA_PATH,
    SAVED_MODELS_DIR,
    TARGET_COLUMN,
)


class ControlledRetrainingPipeline:
    """
    Manages continuous retraining with strict governance validation gates.
    """

    def __init__(self):
        self.metrics_path = METRICS_PATH
        self.active_metrics = self._load_active_metrics()

    def _load_active_metrics(self) -> Dict[str, Any]:
        """Loads baseline benchmark metrics."""
        if self.metrics_path.exists():
            with open(self.metrics_path, "r") as f:
                return json.load(f)
        return {}

    def simulate_new_vintage_data(self, n_new_loans: int = 1500) -> pd.DataFrame:
        """
        Simulates recently matured loans with observed repayment outcomes.
        """
        from data.generate_dataset import generate_credit_risk_dataset
        return generate_credit_risk_dataset(n_samples=n_new_loans, random_state=int(datetime.now().timestamp()) % 10000)

    def run_retraining(
        self,
        new_data: Optional[pd.DataFrame] = None,
        min_auc_threshold: float = 0.90,
        gate_strictness: str = "standard"
    ) -> Dict[str, Any]:
        """
        Executes controlled retraining:
        1. Loads existing training data + appends new loan vintage records.
        2. Engineers features via DataAgent.
        3. Trains new candidate XGBoost model.
        4. Validates on holdout test set.
        5. Governance Gate: Compares against current production benchmark.
           If criteria met -> Promotes to production and overwrites model artifacts.
           If criteria not met -> Rejects deployment and preserves audit record.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] Initiating Controlled Retraining Pipeline...")

        if not RAW_DATA_PATH.exists():
            return {"status": "FAILED", "reason": "Baseline training dataset not found."}

        existing_df = pd.read_csv(RAW_DATA_PATH)
        if new_data is not None and not new_data.empty:
            combined_df = pd.concat([existing_df, new_data], ignore_index=True)
            new_records_count = len(new_data)
        else:
            # Simulate recently matured vintage loans
            simulated_vintage = self.simulate_new_vintage_data(n_new_loans=1500)
            combined_df = pd.concat([existing_df, simulated_vintage], ignore_index=True)
            new_records_count = len(simulated_vintage)

        # Feature engineering
        data_agent = DataAgent()
        engineered_rows = []
        for idx, row in combined_df.iterrows():
            row_dict = row.to_dict()
            feat_df = data_agent.engineer_features(row_dict)
            engineered_rows.append(feat_df.iloc[0])

        X = pd.DataFrame(engineered_rows)[MODEL_FEATURES]
        y = combined_df[TARGET_COLUMN].astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
        candidate_xgb = XGBClassifier(
            n_estimators=180,
            max_depth=5,
            learning_rate=0.07,
            scale_pos_weight=pos_weight,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1
        )
        candidate_xgb.fit(X_train, y_train)

        y_pred = candidate_xgb.predict(X_test)
        y_prob = candidate_xgb.predict_proba(X_test)[:, 1]

        candidate_metrics = {
            "auc_roc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        }

        # Retrieve current baseline
        active_xgb_metrics = self.active_metrics.get("xgboost", {})
        baseline_auc = active_xgb_metrics.get("auc_roc", 0.90)
        baseline_recall = active_xgb_metrics.get("recall", 0.80)

        # Governance Validation Gate Evaluation
        gate_passed = False
        rejection_reasons = []

        if candidate_metrics["auc_roc"] < min_auc_threshold:
            rejection_reasons.append(f"Candidate AUC-ROC ({candidate_metrics['auc_roc']}) below regulatory floor ({min_auc_threshold}).")

        if candidate_metrics["auc_roc"] < (baseline_auc - 0.02):
            rejection_reasons.append(f"Candidate AUC-ROC degrades baseline by > 2% (Candidate: {candidate_metrics['auc_roc']} vs Active: {baseline_auc}).")

        if candidate_metrics["recall"] < (baseline_recall - 0.05):
            rejection_reasons.append(f"Candidate Recall degrades baseline by > 5% (Candidate: {candidate_metrics['recall']} vs Active: {baseline_recall}).")

        if len(rejection_reasons) == 0:
            gate_passed = True

        audit_entry = {
            "retraining_timestamp": timestamp,
            "governance_status": "APPROVED_AND_DEPLOYED" if gate_passed else "REJECTED_BY_GATE",
            "new_loan_records_ingested": new_records_count,
            "total_dataset_size": len(combined_df),
            "candidate_metrics": candidate_metrics,
            "baseline_metrics": active_xgb_metrics,
            "gate_passed": gate_passed,
            "rejection_reasons": rejection_reasons,
        }

        # If gate passed, promote candidate model to production
        if gate_passed:
            # Overwrite artifacts safely
            joblib.dump(candidate_xgb, SAVED_MODELS_DIR / "xgboost.joblib")
            joblib.dump(candidate_xgb, SAVED_MODELS_DIR / "primary_model.joblib")

            # Update metrics JSON
            self.active_metrics["xgboost"] = candidate_metrics
            self.active_metrics["last_retrained"] = timestamp
            self.active_metrics["total_records"] = len(combined_df)
            with open(self.metrics_path, "w") as f:
                json.dump(self.active_metrics, f, indent=4)

            # Persist updated combined data
            combined_df.to_csv(RAW_DATA_PATH, index=False)

        return audit_entry
