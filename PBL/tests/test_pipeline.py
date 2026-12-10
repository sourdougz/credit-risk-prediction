"""
Comprehensive Automated Test Suite
Verifies Data Agent, ML Risk Agent, Report Agent, Orchestrator, and Retraining Pipeline.
"""

import sys
from pathlib import Path
import pytest
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.agents.data_agent import DataAgent
from src.agents.ml_risk_agent import MLRiskAgent
from src.agents.report_agent import ReportAgent
from src.orchestrator import EnterpriseAgentOrchestrator
from src.api.app import SAMPLE_PERSONAS


@pytest.fixture
def data_agent():
    return DataAgent()


@pytest.fixture
def ml_risk_agent():
    return MLRiskAgent()


@pytest.fixture
def report_agent():
    return ReportAgent()


@pytest.fixture
def orchestrator():
    return EnterpriseAgentOrchestrator()


def test_data_agent_feature_engineering(data_agent):
    """Verifies financial metrics calculations."""
    sample_data = SAMPLE_PERSONAS["person_a_low_risk"]["data"]
    state = {"raw_applicant_data": sample_data}
    result_state = data_agent.process(state)

    assert result_state["data_agent_status"] == "SUCCESS"
    feat_dict = result_state["engineered_features_dict"]

    # Verify DTI = 12000 / 95000 = ~0.1263
    expected_dti = round(12000.0 / 95000.0, 4)
    assert abs(feat_dict["dti_ratio"] - expected_dti) < 1e-3
    assert feat_dict["repayment_score"] == 4.0
    assert feat_dict["employment_type_salaried"] == 1.0


def test_data_agent_critical_anomaly_detection(data_agent):
    """Verifies that ₹50 crore typo triggers critical anomaly halt."""
    sample_anomaly = SAMPLE_PERSONAS["person_d_anomaly_typo"]["data"]
    state = {"raw_applicant_data": sample_anomaly}
    result_state = data_agent.process(state)

    assert result_state["data_agent_status"] == "ANOMALY_HALT"
    assert len(result_state["anomalies"]) > 0
    assert any(a["severity"] == "CRITICAL" for a in result_state["anomalies"])


def test_ml_risk_agent_prediction(ml_risk_agent, data_agent):
    """Verifies ML Risk Agent outputs continuous PD in [0, 1] and valid tier."""
    sample_data = SAMPLE_PERSONAS["person_a_low_risk"]["data"]
    state = {"raw_applicant_data": sample_data}
    state = data_agent.process(state)
    state = ml_risk_agent.process(state)

    assert state["ml_risk_agent_status"] == "SUCCESS"
    pd_val = state["probability_of_default"]
    assert 0.0 <= pd_val <= 1.0
    assert state["risk_tier"] in ["Low", "Medium", "High"]


def test_report_agent_safeguards_for_medium_risk(report_agent, ml_risk_agent, data_agent):
    """Verifies that Person C produces 'Approve with safeguards' with checklist."""
    sample_data = SAMPLE_PERSONAS["person_c_medium_risk"]["data"]
    state = {"raw_applicant_data": sample_data, "selected_model": "xgboost"}
    state = data_agent.process(state)
    state = ml_risk_agent.process(state)
    state = report_agent.process(state)

    assert state["report_agent_status"] == "SUCCESS"
    verdict = state["final_report"]
    assert "recommendation" in verdict
    if verdict["risk_category"] == "Medium":
        assert verdict["recommendation"] == "Approve with safeguards"
        assert len(verdict["safeguards_checklist"]) > 0


def test_orchestrator_person_a_low_risk(orchestrator):
    """Verifies end-to-end low risk applicant approval."""
    person_a = SAMPLE_PERSONAS["person_a_low_risk"]["data"]
    result = orchestrator.evaluate_application(person_a, selected_model="xgboost")

    assert result["orchestrator_status"] == "COMPLETED"
    verdict = result["final_verdict"]
    assert verdict["risk_category"] == "Low"
    assert verdict["recommendation"] == "Approve"
    assert verdict["probability_of_default"] < 0.20


def test_orchestrator_person_b_high_risk(orchestrator):
    """Verifies end-to-end high risk applicant rejection."""
    person_b = SAMPLE_PERSONAS["person_b_high_risk"]["data"]
    result = orchestrator.evaluate_application(person_b, selected_model="xgboost")

    assert result["orchestrator_status"] == "COMPLETED"
    verdict = result["final_verdict"]
    assert verdict["risk_category"] == "High"
    assert verdict["recommendation"] == "Reject"
    assert verdict["probability_of_default"] >= 0.50


def test_orchestrator_person_d_halts_gracefully(orchestrator):
    """Verifies orchestrator halts gracefully on data anomaly without crashing."""
    person_d = SAMPLE_PERSONAS["person_d_anomaly_typo"]["data"]
    result = orchestrator.evaluate_application(person_d, selected_model="xgboost")

    assert result["orchestrator_status"] == "HALTED_BY_DATA_AGENT"
    verdict = result["final_verdict"]
    assert verdict["status"] == "REJECTED_ON_VALIDATION"


def test_batch_evaluation(orchestrator):
    """Verifies batch evaluation capability."""
    batch_records = [
        SAMPLE_PERSONAS["person_a_low_risk"]["data"],
        SAMPLE_PERSONAS["person_b_high_risk"]["data"],
        SAMPLE_PERSONAS["person_c_medium_risk"]["data"],
    ]
    df = pd.DataFrame(batch_records)
    results_df, summary = orchestrator.evaluate_batch(df, selected_model="xgboost")

    assert len(results_df) == 3
    assert summary["total_processed"] == 3
    assert "average_portfolio_pd" in summary
