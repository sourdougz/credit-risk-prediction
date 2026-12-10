"""
Enterprise Agent Orchestrator
Coordinates multi-agent collaboration: Data Agent -> ML Risk Agent -> Report Agent.
Manages state transitions, audit logging, latency tracking, and batch evaluation.
"""

from datetime import datetime
import time
from typing import Any, Dict, List, Optional
import pandas as pd

from src.agents.data_agent import DataAgent
from src.agents.ml_risk_agent import MLRiskAgent
from src.agents.report_agent import ReportAgent


class EnterpriseAgentOrchestrator:
    """
    Central orchestrator managing the full lifecycle of credit risk evaluation.
    Ensures correct execution sequence, passes state across specialized agents,
    and captures end-to-end auditability.
    """

    def __init__(self, default_model: str = "xgboost"):
        self.data_agent = DataAgent()
        self.ml_risk_agent = MLRiskAgent(default_model=default_model)
        self.report_agent = ReportAgent()
        self.orchestration_history = []

    def evaluate_application(
        self,
        applicant_data: Dict[str, Any],
        selected_model: str = "xgboost",
        application_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Runs the full sequential Multi-Agent pipeline:
        1. Loan Officer submission
        2. Data Agent (Validation, Anomaly Detection, Cleaning, Feature Engineering)
        3. ML Risk Agent (Inference, Probability of Default, Risk Categorization)
        4. Report Agent (SHAP Explainability, Risk Drivers, Safeguards Checklist)
        5. Consolidated Output with Full Execution Trace
        """
        start_time = time.time()
        app_id = application_id or f"APP-{datetime.now().strftime('%Y%m%d%H%M%S')}"

        # Initialize shared workflow state
        state: Dict[str, Any] = {
            "application_id": app_id,
            "raw_applicant_data": applicant_data,
            "selected_model": selected_model,
            "orchestrator_start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "agent_steps": [],
        }

        # --- STEP 1: DATA AGENT ---
        step1_start = time.time()
        state = self.data_agent.process(state)
        step1_duration = round((time.time() - step1_start) * 1000, 2)
        state["agent_steps"].append({
            "agent": "Data Agent",
            "status": state.get("data_agent_status"),
            "duration_ms": step1_duration,
            "summary": "Completed data validation, anomaly scanning, and feature engineering."
            if state.get("data_agent_status") == "SUCCESS"
            else f"Data Agent halted: {state.get('error_message')}",
            "logs": state.get("data_agent_logs", []),
        })

        # Check for critical halts (e.g. ₹50 crore typo anomaly or invalid data)
        if state.get("data_agent_status") in ["FAILED", "ANOMALY_HALT"]:
            total_duration = round((time.time() - start_time) * 1000, 2)
            state["orchestrator_status"] = "HALTED_BY_DATA_AGENT"
            state["total_latency_ms"] = total_duration
            state["final_verdict"] = {
                "application_id": app_id,
                "status": "REJECTED_ON_VALIDATION",
                "recommendation": "Reject / Invalid Application",
                "risk_category": "Anomaly Detected",
                "probability_of_default": None,
                "executive_summary": state.get("error_message"),
                "anomalies": state.get("anomalies", []),
                "safeguards_checklist": ["Correct suspicious data fields and resubmit application."],
                "key_drivers": {"factors_increasing_risk": [], "factors_reducing_risk": []},
            }
            self.orchestration_history.append(state)
            return state

        # --- STEP 2: ML RISK AGENT ---
        step2_start = time.time()
        state = self.ml_risk_agent.process(state)
        step2_duration = round((time.time() - step2_start) * 1000, 2)
        state["agent_steps"].append({
            "agent": "ML Risk Agent",
            "status": state.get("ml_risk_agent_status"),
            "duration_ms": step2_duration,
            "summary": f"Predicted PD = {state.get('probability_of_default')} ({state.get('risk_tier')} Risk) via {selected_model}.",
            "logs": state.get("ml_risk_agent_logs", []),
        })

        # --- STEP 3: REPORT AGENT ---
        step3_start = time.time()
        state = self.report_agent.process(state)
        step3_duration = round((time.time() - step3_start) * 1000, 2)
        state["agent_steps"].append({
            "agent": "Report Agent",
            "status": state.get("report_agent_status"),
            "duration_ms": step3_duration,
            "summary": f"Formulated recommendation: '{state.get('decision')}' with SHAP explanation drivers.",
            "logs": state.get("report_agent_logs", []),
        })

        # Wrap up execution
        total_duration = round((time.time() - start_time) * 1000, 2)
        state["orchestrator_status"] = "COMPLETED"
        state["total_latency_ms"] = total_duration
        state["final_verdict"] = state.get("final_report", {})

        self.orchestration_history.append(state)
        return state

    def evaluate_batch(
        self,
        applicants_df: pd.DataFrame,
        selected_model: str = "xgboost"
    ) -> (pd.DataFrame, Dict[str, Any]):
        """
        Evaluates a portfolio of loan applicants in batch mode.
        Returns detailed results DataFrame and portfolio aggregate risk distribution.
        """
        results = []
        for idx, row in applicants_df.iterrows():
            row_dict = row.to_dict()
            app_id = row_dict.get("applicant_id", f"APP-BATCH-{idx:04d}")
            eval_res = self.evaluate_application(row_dict, selected_model=selected_model, application_id=app_id)
            verdict = eval_res.get("final_verdict", {})

            results.append({
                "application_id": app_id,
                "monthly_income": row_dict.get("monthly_income"),
                "monthly_debt": row_dict.get("monthly_debt"),
                "credit_score": row_dict.get("credit_score"),
                "credit_utilisation_pct": row_dict.get("credit_utilisation_pct"),
                "loan_amount": row_dict.get("loan_amount"),
                "probability_of_default": verdict.get("probability_of_default"),
                "probability_of_default_pct": verdict.get("probability_of_default_pct"),
                "risk_category": verdict.get("risk_category"),
                "recommendation": verdict.get("recommendation"),
                "status": eval_res.get("orchestrator_status"),
            })

        results_df = pd.DataFrame(results)

        # Portfolio aggregate statistics
        valid_df = results_df.dropna(subset=["probability_of_default"])
        portfolio_summary = {
            "total_processed": len(results_df),
            "approved_standard": int((results_df["recommendation"] == "Approve").sum()),
            "approved_safeguards": int((results_df["recommendation"] == "Approve with safeguards").sum()),
            "rejected": int((results_df["recommendation"] == "Reject").sum()),
            "anomalies_halted": int((results_df["status"] != "COMPLETED").sum()),
            "average_portfolio_pd": round(float(valid_df["probability_of_default"].mean()), 4) if not valid_df.empty else 0.0,
        }

        return results_df, portfolio_summary
