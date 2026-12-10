"""
ML Risk Agent
Loads trained machine learning models, executes inference, predicts Probability of Default (PD),
and maps the applicant into institutional risk tiers (Low, Medium, High).
"""

from pathlib import Path
from typing import Any, Dict
import joblib
import numpy as np
import pandas as pd

from src.agents.base_agent import BaseAgent
from src.config import (
    MODEL_FEATURES,
    PD_HIGH_THRESHOLD,
    PD_LOW_THRESHOLD,
    SAVED_MODELS_DIR,
)


class MLRiskAgent(BaseAgent):
    """
    ML Risk Agent handles model inference and Probability of Default (PD) scoring.
    Supports XGBoost, Random Forest, and Logistic Regression.
    """

    def __init__(self, default_model: str = "xgboost"):
        super().__init__(
            name="ML Risk Agent",
            description="Predicts Probability of Default (PD) using trained ML models and categorizes risk bands."
        )
        self.default_model_type = default_model
        self.models = {}
        self.scaler = None
        self._load_artifacts()

    def _load_artifacts(self):
        """Loads serialized models and scalers from disk."""
        try:
            scaler_path = SAVED_MODELS_DIR / "scaler.joblib"
            if scaler_path.exists():
                self.scaler = joblib.load(scaler_path)

            for model_name in ["xgboost", "random_forest", "logistic_regression", "primary_model"]:
                model_path = SAVED_MODELS_DIR / f"{model_name}.joblib"
                if model_path.exists():
                    self.models[model_name] = joblib.load(model_path)
            self.log(f"Loaded {len(self.models)} trained models successfully.")
        except Exception as e:
            self.log(f"Error loading models: {str(e)}", level="ERROR")

    def get_risk_tier(self, pd_value: float) -> (str, str):
        """
        Maps continuous Probability of Default (PD) into categorical risk tiers:
        - Low Risk: PD < 0.20
        - Medium Risk: 0.20 <= PD < 0.50
        - High Risk: PD >= 0.50
        """
        if pd_value < PD_LOW_THRESHOLD:
            return "Low", "Lower estimated risk - strong repayment capacity and credit indicators."
        elif pd_value < PD_HIGH_THRESHOLD:
            return "Medium", "Moderate estimated risk - balanced positive and risk factors, requires safeguards."
        else:
            return "High", "Higher estimated risk - elevated probability of delinquency or default."

    def predict(self, feature_df: pd.DataFrame, model_type: str = None) -> Dict[str, Any]:
        """Runs model inference on engineered features."""
        model_key = model_type or self.default_model_type

        # Fallback to primary_model if specified model isn't found
        if model_key not in self.models:
            model_key = "primary_model" if "primary_model" in self.models else next(iter(self.models.keys()))

        model = self.models[model_key]

        # Ensure correct column ordering
        features = feature_df[MODEL_FEATURES]

        # Apply scaling if logistic regression
        if model_key == "logistic_regression" and self.scaler is not None:
            features_input = self.scaler.transform(features)
        else:
            features_input = features

        # Predict probability of class 1 (Default)
        prob_default = float(model.predict_proba(features_input)[0, 1])
        prob_default = round(prob_default, 4)

        # Risk tier classification
        tier, tier_desc = self.get_risk_tier(prob_default)

        # Confidence: distance from decision threshold 0.5
        confidence = round(1.0 - (2.0 * abs(prob_default - 0.5)), 4)  # uncertainty near 0.5, confidence higher at extremes

        return {
            "model_type": model_key,
            "probability_of_default": prob_default,
            "probability_of_default_pct": round(prob_default * 100.0, 2),
            "risk_tier": tier,
            "risk_description": tier_desc,
            "pd_thresholds": {
                "low_cutoff": PD_LOW_THRESHOLD,
                "high_cutoff": PD_HIGH_THRESHOLD,
            },
            "model_confidence": round(abs(prob_default - 0.5) * 200, 1), # % confidence
        }

    def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes ML Risk Agent processing:
        1. Verifies Data Agent produced clean engineered features
        2. Executes ML model inference
        3. Formats risk assessment state
        """
        self.clear_logs()
        self.log("Received preprocessed features for risk prediction.")

        if state.get("data_agent_status") != "SUCCESS":
            self.log("Aborting risk evaluation: Data Agent reported failure or critical anomaly.", level="ERROR")
            state["ml_risk_agent_status"] = "SKIPPED"
            return state

        feature_df = state.get("feature_df")
        if feature_df is None or feature_df.empty:
            self.log("Feature matrix is missing or empty.", level="ERROR")
            state["ml_risk_agent_status"] = "FAILED"
            state["error_message"] = "ML Risk Agent received empty feature matrix."
            return state

        selected_model = state.get("selected_model", self.default_model_type)
        prediction_results = self.predict(feature_df, model_type=selected_model)

        self.log(
            f"Calculated Probability of Default (PD): {prediction_results['probability_of_default']} "
            f"({prediction_results['probability_of_default_pct']}%) -> Categorized as {prediction_results['risk_tier']} Risk."
        )

        state["ml_risk_agent_status"] = "SUCCESS"
        state["risk_assessment"] = prediction_results
        state["probability_of_default"] = prediction_results["probability_of_default"]
        state["risk_tier"] = prediction_results["risk_tier"]
        state["ml_risk_agent_logs"] = self.get_logs()

        return state
