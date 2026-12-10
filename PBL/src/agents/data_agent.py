"""
Data Agent
Responsible for data validation, missing value imputation, cleaning, anomaly detection,
categorical encoding, and feature engineering.
"""

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from src.agents.base_agent import BaseAgent
from src.config import (
    ANOMALY_RULES,
    MODEL_FEATURES,
    RAW_CATEGORICAL_FEATURES,
    RAW_NUMERICAL_FEATURES,
    REPAYMENT_HISTORY_MAP,
)


class DataAgent(BaseAgent):
    """
    Data Agent validates applicant data, flags anomalies, imputes missing values,
    and engineers features for downstream ML models.
    """

    def __init__(self):
        super().__init__(
            name="Data Agent",
            description="Performs data validation, anomaly detection, missing value treatment, and feature engineering."
        )

    def validate_input(self, raw_data: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Checks for missing required fields and general structural validity."""
        errors = []
        required_fields = RAW_NUMERICAL_FEATURES + RAW_CATEGORICAL_FEATURES
        for field in required_fields:
            if field not in raw_data or raw_data[field] is None:
                errors.append(f"Missing required field: '{field}'")
        return len(errors) == 0, errors

    def detect_anomalies(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Detects unrealistic or suspicious values.
        E.g., monthly income entered as 50 crore, negative age, impossible tenure.
        """
        anomalies = []

        # Check numerical boundaries
        for field, rules in ANOMALY_RULES.items():
            if field in data and data[field] is not None:
                val = float(data[field])
                if "min" in rules and val < rules["min"]:
                    anomalies.append({
                        "field": field,
                        "value": val,
                        "severity": "CRITICAL",
                        "message": f"Value {val} is below acceptable minimum ({rules['min']})."
                    })
                elif "max" in rules and val > rules["max"]:
                    anomalies.append({
                        "field": field,
                        "value": val,
                        "severity": "CRITICAL",
                        "message": f"Value {val} exceeds acceptable maximum ({rules['max']}) - likely data entry typo (e.g. ₹50 crore entry error)."
                    })
                elif "warn_above" in rules and val > rules["warn_above"]:
                    anomalies.append({
                        "field": field,
                        "value": val,
                        "severity": "WARNING",
                        "message": f"Value {val} is unusually high (exceeds warning threshold {rules['warn_above']})."
                    })

        # Logic checks
        if "monthly_debt" in data and "monthly_income" in data:
            inc = float(data["monthly_income"])
            debt = float(data["monthly_debt"])
            if inc > 0 and (debt / inc) > 2.0:
                anomalies.append({
                    "field": "dti_ratio",
                    "value": round(debt / inc, 2),
                    "severity": "WARNING",
                    "message": "Monthly debt is more than double the monthly income (DTI > 200%)."
                })

        return anomalies

    def handle_missing_values(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Provides fallback defaults for optional or missing fields."""
        cleaned = dict(data)

        defaults = {
            "monthly_income": 50000.0,
            "monthly_debt": 15000.0,
            "age": 35,
            "employment_months": 24,
            "credit_score": 650,
            "credit_utilisation_pct": 35.0,
            "loan_amount": 200000.0,
            "loan_tenure_months": 36,
            "employment_type": "salaried",
            "repayment_history": "mostly_positive",
            "loan_purpose": "personal",
        }

        for key, default_val in defaults.items():
            if key not in cleaned or cleaned[key] is None or cleaned[key] == "":
                cleaned[key] = default_val
                self.log(f"Imputed missing field '{key}' with default: {default_val}", level="WARNING")

        return cleaned

    def engineer_features(self, data: Dict[str, Any]) -> pd.DataFrame:
        """
        Calculates domain-specific credit risk metrics:
        - Debt-to-Income (DTI)
        - Loan-to-Income (LTI)
        - Repayment Score (numerical mapping)
        - Employment Stability Score
        - One-hot categorical encodings
        """
        income = max(float(data["monthly_income"]), 1.0)
        debt = float(data["monthly_debt"])
        loan_amount = float(data["loan_amount"])
        emp_months = float(data["employment_months"])
        emp_type = str(data["employment_type"]).lower()
        repay_hist = str(data["repayment_history"]).lower()
        purpose = str(data["loan_purpose"]).lower()

        # 1. DTI Ratio
        dti_ratio = round(debt / income, 4)

        # 2. Loan to Annual Income Ratio
        annual_income = income * 12.0
        loan_to_income_ratio = round(loan_amount / annual_income, 4)

        # 3. Repayment Score
        repayment_score = REPAYMENT_HISTORY_MAP.get(repay_hist, 2.5)

        # 4. Employment Stability Score (0 to 1 scale)
        # Scaled by tenure and stability of category
        emp_type_multipliers = {
            "salaried": 1.0,
            "business": 0.85,
            "self_employed": 0.75,
            "unemployed": 0.1,
        }
        multiplier = emp_type_multipliers.get(emp_type, 0.7)
        tenure_factor = min(emp_months / 60.0, 1.0)  # capped at 5 years
        employment_stability_score = round(multiplier * (0.3 + 0.7 * tenure_factor), 4)

        # Construct single-row DataFrame
        features_dict = {
            "monthly_income": income,
            "monthly_debt": debt,
            "age": float(data["age"]),
            "employment_months": emp_months,
            "credit_score": float(data["credit_score"]),
            "credit_utilisation_pct": float(data["credit_utilisation_pct"]),
            "loan_amount": loan_amount,
            "loan_tenure_months": float(data["loan_tenure_months"]),
            "dti_ratio": dti_ratio,
            "loan_to_income_ratio": loan_to_income_ratio,
            "repayment_score": repayment_score,
            "employment_stability_score": employment_stability_score,
            # One-hot encoded employment types
            "employment_type_salaried": 1.0 if emp_type == "salaried" else 0.0,
            "employment_type_self_employed": 1.0 if emp_type == "self_employed" else 0.0,
            "employment_type_business": 1.0 if emp_type == "business" else 0.0,
            "employment_type_unemployed": 1.0 if emp_type == "unemployed" else 0.0,
            # One-hot encoded loan purposes
            "loan_purpose_business": 1.0 if purpose == "business" else 0.0,
            "loan_purpose_debt_consolidation": 1.0 if purpose == "debt_consolidation" else 0.0,
            "loan_purpose_education": 1.0 if purpose == "education" else 0.0,
            "loan_purpose_home_improvement": 1.0 if purpose == "home_improvement" else 0.0,
            "loan_purpose_personal": 1.0 if purpose == "personal" else 0.0,
        }

        # Ensure exact column order as expected by MODEL_FEATURES
        feature_df = pd.DataFrame([features_dict])[MODEL_FEATURES]
        return feature_df

    def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes Data Agent workflow:
        1. Validate raw applicant data
        2. Check for anomalies / suspicious entries
        3. Impute / clean missing values
        4. Engineer financial ratio features
        """
        self.clear_logs()
        self.log("Received applicant payload for validation and preprocessing.")
        raw_data = state.get("raw_applicant_data", {})

        # Step 1: Validate
        is_valid, validation_errors = self.validate_input(raw_data)
        if not is_valid:
            self.log(f"Validation failed: {validation_errors}", level="ERROR")
            state["data_agent_status"] = "FAILED"
            state["validation_errors"] = validation_errors
            return state

        # Step 2: Anomaly Detection
        anomalies = self.detect_anomalies(raw_data)
        critical_anomalies = [a for a in anomalies if a["severity"] == "CRITICAL"]
        if critical_anomalies:
            self.log(f"Critical anomaly detected: {critical_anomalies}", level="ERROR")
            state["data_agent_status"] = "ANOMALY_HALT"
            state["anomalies"] = anomalies
            state["error_message"] = f"Application rejected by Data Agent due to critical anomalies: {[a['message'] for a in critical_anomalies]}"
            return state

        if anomalies:
            self.log(f"Identified {len(anomalies)} non-critical anomalies / warnings.", level="WARNING")

        # Step 3: Missing value handling
        cleaned_data = self.handle_missing_values(raw_data)

        # Step 4: Feature engineering
        engineered_df = self.engineer_features(cleaned_data)
        self.log("Successfully performed feature engineering (DTI, LTI, Repayment Score, Stability Score).")

        # Update state
        state["data_agent_status"] = "SUCCESS"
        state["cleaned_data"] = cleaned_data
        state["anomalies"] = anomalies
        state["feature_df"] = engineered_df
        state["engineered_features_dict"] = engineered_df.iloc[0].to_dict()
        state["data_agent_logs"] = self.get_logs()

        return state
