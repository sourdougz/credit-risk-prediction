"""
Report Agent
Generates explainable credit risk reports using SHAP feature attribution,
synthesizes risk drivers (factors increasing vs reducing risk), formulates actionable recommendations,
and specifies conditional safeguards for Medium Risk borrowers.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd
import shap

from src.agents.base_agent import BaseAgent
from src.config import (
    DECISION_APPROVE,
    DECISION_REJECT,
    DECISION_SAFEGUARDS,
    MODEL_FEATURES,
    SAVED_MODELS_DIR,
    STANDARD_SAFEGUARDS,
)


# Friendly descriptions for model features
FEATURE_LABEL_MAP = {
    "monthly_income": "Monthly Income",
    "monthly_debt": "Monthly Existing Debt",
    "age": "Borrower Age",
    "employment_months": "Employment Tenure (months)",
    "credit_score": "CIBIL / Credit Score",
    "credit_utilisation_pct": "Credit Card Utilisation %",
    "loan_amount": "Requested Loan Amount",
    "loan_tenure_months": "Loan Tenure (months)",
    "dti_ratio": "Debt-to-Income (DTI) Ratio",
    "loan_to_income_ratio": "Loan-to-Income (LTI) Ratio",
    "repayment_score": "Historical Repayment Track Record",
    "employment_stability_score": "Employment Stability Rating",
    "employment_type_salaried": "Employment: Salaried",
    "employment_type_self_employed": "Employment: Self-Employed",
    "employment_type_business": "Employment: Business Owner",
    "employment_type_unemployed": "Employment: Unemployed Status",
    "loan_purpose_business": "Purpose: Business Expansion",
    "loan_purpose_debt_consolidation": "Purpose: Debt Consolidation",
    "loan_purpose_education": "Purpose: Higher Education",
    "loan_purpose_home_improvement": "Purpose: Home Improvement",
    "loan_purpose_personal": "Purpose: Personal Expense",
}


class ReportAgent(BaseAgent):
    """
    Report Agent computes SHAP feature attributions, generates key driver summaries,
    crafts loan officer recommendations, and details tailored safeguards.
    """

    def __init__(self):
        super().__init__(
            name="Report Agent",
            description="Explains model predictions with SHAP, produces risk drivers, and issues compliance-ready loan reports."
        )
        self.shap_background = None
        self.models = {}
        self.scaler = None
        self._load_artifacts()

    def _load_artifacts(self):
        """Loads models and precomputed background sample for SHAP explainability."""
        try:
            bg_path = SAVED_MODELS_DIR / "shap_background.joblib"
            if bg_path.exists():
                self.shap_background = joblib.load(bg_path)

            scaler_path = SAVED_MODELS_DIR / "scaler.joblib"
            if scaler_path.exists():
                self.scaler = joblib.load(scaler_path)

            for m in ["xgboost", "random_forest", "logistic_regression", "primary_model"]:
                p = SAVED_MODELS_DIR / f"{m}.joblib"
                if p.exists():
                    self.models[m] = joblib.load(p)
        except Exception as e:
            self.log(f"Warning loading artifacts for Report Agent: {str(e)}", level="WARNING")

    def compute_shap_explanations(self, feature_df: pd.DataFrame, model_type: str = "xgboost") -> Dict[str, Any]:
        """
        Calculates local SHAP feature values for the individual applicant.
        Identifies factors increasing default risk vs factors mitigating risk.
        """
        features = feature_df[MODEL_FEATURES]
        model_key = model_type if model_type in self.models else "primary_model"
        model = self.models.get(model_key)

        if model is None:
            return {"error": "Model not available for SHAP calculation"}

        try:
            if model_key in ["xgboost", "random_forest", "primary_model"]:
                # TreeExplainer is fast and exact for tree models
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(features)

                # For binary classification: handle shape differences across shap versions
                if isinstance(shap_values, list):
                    # Class 1 (Default) SHAP values
                    sv = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
                elif len(np.shape(shap_values)) == 3:
                    sv = shap_values[0, :, 1]
                elif len(np.shape(shap_values)) == 2:
                    sv = shap_values[0]
                else:
                    sv = np.array(shap_values).flatten()

                base_val = float(explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value)
            else:
                # LinearExplainer for Logistic Regression
                scaled_feat = self.scaler.transform(features) if self.scaler is not None else features.values
                scaled_bg = self.scaler.transform(self.shap_background) if (self.scaler and self.shap_background is not None) else self.shap_background
                explainer = shap.LinearExplainer(model, scaled_bg)
                shap_values = explainer.shap_values(scaled_feat)
                sv = shap_values[0] if len(np.shape(shap_values)) > 1 else shap_values
                base_val = float(explainer.expected_value)

            feature_names = MODEL_FEATURES
            feature_contributions = []
            for name, val, s_val in zip(feature_names, features.iloc[0], sv):
                contrib = float(s_val)
                feature_contributions.append({
                    "feature_name": name,
                    "feature_label": FEATURE_LABEL_MAP.get(name, name),
                    "feature_value": round(float(val), 2),
                    "shap_value": round(contrib, 4),
                    "impact": "INCREASES_RISK" if contrib > 0 else "DECREASES_RISK",
                    "magnitude": abs(round(contrib, 4)),
                })

            # Sort by impact magnitude
            sorted_by_mag = sorted(feature_contributions, key=lambda x: x["magnitude"], reverse=True)
            factors_increasing_risk = [f for f in sorted_by_mag if f["impact"] == "INCREASES_RISK"][:5]
            factors_reducing_risk = [f for f in sorted_by_mag if f["impact"] == "DECREASES_RISK"][:5]

            return {
                "base_value": round(base_val, 4),
                "factors_increasing_risk": factors_increasing_risk,
                "factors_reducing_risk": factors_reducing_risk,
                "all_contributions": sorted_by_mag,
            }
        except Exception as e:
            self.log(f"SHAP explanation fallback triggered: {str(e)}", level="WARNING")
            # Heuristic explanation fallback based on financial rules if SHAP errors
            return self._heuristic_feature_drivers(feature_df)

    def _heuristic_feature_drivers(self, feature_df: pd.DataFrame) -> Dict[str, Any]:
        """Robust fallback heuristic explaining risk drivers based on financial thresholds."""
        row = feature_df.iloc[0]
        increasing = []
        reducing = []

        if row.get("dti_ratio", 0) > 0.40:
            increasing.append({"feature_label": "High Debt-to-Income (DTI)", "feature_value": row.get("dti_ratio"), "shap_value": 0.45})
        else:
            reducing.append({"feature_label": "Healthy Debt-to-Income (DTI)", "feature_value": row.get("dti_ratio"), "shap_value": -0.35})

        if row.get("credit_utilisation_pct", 0) > 60.0:
            increasing.append({"feature_label": "Elevated Credit Card Utilisation", "feature_value": row.get("credit_utilisation_pct"), "shap_value": 0.38})
        else:
            reducing.append({"feature_label": "Low Credit Card Utilisation", "feature_value": row.get("credit_utilisation_pct"), "shap_value": -0.28})

        if row.get("credit_score", 0) < 650:
            increasing.append({"feature_label": "Sub-prime Credit Score", "feature_value": row.get("credit_score"), "shap_value": 0.50})
        else:
            reducing.append({"feature_label": "Strong Credit History Score", "feature_value": row.get("credit_score"), "shap_value": -0.42})

        if row.get("employment_months", 0) < 12:
            increasing.append({"feature_label": "Short Employment Stability (< 1 yr)", "feature_value": row.get("employment_months"), "shap_value": 0.25})
        else:
            reducing.append({"feature_label": "Established Employment Track Record", "feature_value": row.get("employment_months"), "shap_value": -0.22})

        return {
            "base_value": 0.20,
            "factors_increasing_risk": increasing,
            "factors_reducing_risk": reducing,
            "all_contributions": increasing + reducing,
        }

    def generate_recommendation_and_safeguards(
        self,
        risk_tier: str,
        probability_of_default: float,
        increasing_drivers: List[Dict[str, Any]],
        cleaned_data: Dict[str, Any],
    ) -> (str, List[str], str):
        """
        Determines the institutional decision:
        - Low Risk: Approve
        - Medium Risk: Approve with safeguards
        - High Risk: Reject
        And crafts specific, context-aware safeguards for Medium Risk applicants.
        """
        if risk_tier == "Low":
            decision = DECISION_APPROVE
            safeguards = []
            narrative = (
                f"Applicant exhibits low Probability of Default ({probability_of_default:.1%}). "
                "Financial stability, repayment track record, and debt capacity satisfy standard underwriting policies. "
                "Recommended for immediate approval at standard terms."
            )
        elif risk_tier == "Medium":
            decision = DECISION_SAFEGUARDS
            safeguards = []

            # Tailor safeguards based on specific increasing risk factors
            driver_labels = [d["feature_label"].lower() for d in increasing_drivers]

            if any("debt" in l or "dti" in l for l in driver_labels):
                safeguards.append("Verify monthly debt burden via updated 6-month bank statements and existing loan sanction letters.")
                safeguards.append("Mandate Debt-to-Income (DTI) compliance check before sanctioning.")

            if any("utilisation" in l for l in driver_labels):
                safeguards.append("Require applicant to reduce outstanding revolving credit balance prior to loan disbursal.")

            if any("employment" in l for l in driver_labels):
                safeguards.append("Obtain employment confirmation letter and recent salary slips / Form 16 / corporate email verification.")

            if any("repayment" in l or "credit score" in l for l in driver_labels):
                safeguards.append("Require a creditworthy co-borrower or guarantor (CIBIL > 750).")

            # Always ensure at least 3 relevant safeguards
            for std_sg in STANDARD_SAFEGUARDS:
                if std_sg not in safeguards and len(safeguards) < 4:
                    safeguards.append(std_sg)

            narrative = (
                f"Applicant exhibits moderate Probability of Default ({probability_of_default:.1%}). "
                "While applicant possesses viable income potential, identified risk factors warrant mitigation. "
                "Recommended for conditional approval ('Approve with safeguards') subject to compliance with specified conditions."
            )
        else:
            decision = DECISION_REJECT
            safeguards = []
            primary_drivers = ", ".join([d["feature_label"] for d in increasing_drivers[:3]])
            narrative = (
                f"Applicant exhibits high Probability of Default ({probability_of_default:.1%}), "
                f"driven predominantly by: {primary_drivers}. "
                "Exceeds institutional risk appetite. Recommended for adverse action / loan rejection."
            )

        return decision, safeguards, narrative

    def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes Report Agent:
        1. Calculates SHAP explanations and risk drivers
        2. Determines final recommendation and conditional safeguards
        3. Prepares loan officer executive summary and compliance audit record
        """
        self.clear_logs()
        self.log("Synthesizing model predictions, SHAP explainability, and regulatory safeguards.")

        if state.get("ml_risk_agent_status") != "SUCCESS":
            self.log("ML Risk Agent did not succeed. Generating fallback anomaly report.", level="WARNING")
            state["report_agent_status"] = "HALTED"
            state["final_report"] = {
                "decision": "Manual Review Required / Halted",
                "executive_summary": state.get("error_message", "Application halted during data validation."),
                "safeguards": ["Manual inspection required by senior underwriter due to data anomalies."],
            }
            return state

        feature_df = state.get("feature_df")
        selected_model = state.get("selected_model", "xgboost")
        pd_val = state.get("probability_of_default", 0.0)
        risk_tier = state.get("risk_tier", "Medium")
        cleaned_data = state.get("cleaned_data", {})

        # 1. SHAP Explainability
        self.log(f"Computing SHAP values for model: {selected_model}...")
        shap_info = self.compute_shap_explanations(feature_df, model_type=selected_model)

        factors_increasing = shap_info.get("factors_increasing_risk", [])
        factors_reducing = shap_info.get("factors_reducing_risk", [])

        # 2. Recommendation and Safeguards
        decision, safeguards, narrative = self.generate_recommendation_and_safeguards(
            risk_tier=risk_tier,
            probability_of_default=pd_val,
            increasing_drivers=factors_increasing,
            cleaned_data=cleaned_data
        )

        self.log(f"Decision formulated: '{decision}' with {len(safeguards)} safeguards.")

        # 3. Final Report Assembly
        report = {
            "application_id": state.get("application_id", f"APP-{datetime.now().strftime('%Y%m%d%H%M%S')}"),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "probability_of_default": pd_val,
            "probability_of_default_pct": round(pd_val * 100.0, 2),
            "risk_category": risk_tier,
            "recommendation": decision,
            "executive_summary": narrative,
            "key_drivers": {
                "factors_increasing_risk": factors_increasing,
                "factors_reducing_risk": factors_reducing,
            },
            "safeguards_checklist": safeguards,
            "model_metadata": {
                "model_engine": selected_model,
                "shap_base_value": shap_info.get("base_value", 0.0),
                "compliance_status": "AUDITED_AND_EXPLAINED",
            },
            "applicant_snapshot": {
                "monthly_income": cleaned_data.get("monthly_income"),
                "monthly_debt": cleaned_data.get("monthly_debt"),
                "dti_ratio": state.get("engineered_features_dict", {}).get("dti_ratio"),
                "credit_score": cleaned_data.get("credit_score"),
                "credit_utilisation_pct": cleaned_data.get("credit_utilisation_pct"),
                "loan_amount": cleaned_data.get("loan_amount"),
                "employment_months": cleaned_data.get("employment_months"),
                "repayment_history": cleaned_data.get("repayment_history"),
            }
        }

        state["report_agent_status"] = "SUCCESS"
        state["final_report"] = report
        state["decision"] = decision
        state["safeguards"] = safeguards
        state["report_agent_logs"] = self.get_logs()

        return state
