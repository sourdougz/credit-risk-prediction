"""
Test Runner using Standard Library Unittest
Runs all test cases for Data Agent, ML Risk Agent, Report Agent, and Orchestrator.
"""

import sys
import unittest
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.agents.data_agent import DataAgent
from src.agents.ml_risk_agent import MLRiskAgent
from src.agents.report_agent import ReportAgent
from src.orchestrator import EnterpriseAgentOrchestrator
from src.api.app import SAMPLE_PERSONAS


class TestCreditRiskMultiAgentPipeline(unittest.TestCase):

    def setUp(self):
        self.data_agent = DataAgent()
        self.ml_risk_agent = MLRiskAgent()
        self.report_agent = ReportAgent()
        self.orchestrator = EnterpriseAgentOrchestrator()

    def test_01_feature_engineering(self):
        """Test feature engineering calculations (DTI, repayment score, encodings)."""
        sample_data = SAMPLE_PERSONAS["person_a_low_risk"]["data"]
        state = {"raw_applicant_data": sample_data}
        result_state = self.data_agent.process(state)

        self.assertEqual(result_state["data_agent_status"], "SUCCESS")
        feat_dict = result_state["engineered_features_dict"]
        expected_dti = round(12000.0 / 95000.0, 4)
        self.assertAlmostEqual(feat_dict["dti_ratio"], expected_dti, places=3)
        self.assertEqual(feat_dict["repayment_score"], 4.0)
        self.assertEqual(feat_dict["employment_type_salaried"], 1.0)
        print("  ✓ Feature engineering verified successfully.")

    def test_02_critical_anomaly_detection(self):
        """Test detection of critical anomaly (e.g. ₹50 crore typo)."""
        sample_anomaly = SAMPLE_PERSONAS["person_d_anomaly_typo"]["data"]
        state = {"raw_applicant_data": sample_anomaly}
        result_state = self.data_agent.process(state)

        self.assertEqual(result_state["data_agent_status"], "ANOMALY_HALT")
        self.assertTrue(len(result_state["anomalies"]) > 0)
        self.assertTrue(any(a["severity"] == "CRITICAL" for a in result_state["anomalies"]))
        print("  ✓ Anomaly detection caught ₹50 crore typo as critical anomaly.")

    def test_03_ml_risk_agent_prediction(self):
        """Test ML Risk Agent inference and Probability of Default calculation."""
        sample_data = SAMPLE_PERSONAS["person_a_low_risk"]["data"]
        state = {"raw_applicant_data": sample_data}
        state = self.data_agent.process(state)
        state = self.ml_risk_agent.process(state)

        self.assertEqual(state["ml_risk_agent_status"], "SUCCESS")
        pd_val = state["probability_of_default"]
        self.assertTrue(0.0 <= pd_val <= 1.0)
        self.assertIn(state["risk_tier"], ["Low", "Medium", "High"])
        print(f"  ✓ ML Risk Agent calculated PD = {pd_val:.4f} ({state['risk_tier']} Risk).")

    def test_04_orchestrator_person_a_low_risk(self):
        """Test end-to-end evaluation of Person A (Low Risk)."""
        person_a = SAMPLE_PERSONAS["person_a_low_risk"]["data"]
        result = self.orchestrator.evaluate_application(person_a, selected_model="xgboost")

        self.assertEqual(result["orchestrator_status"], "COMPLETED")
        verdict = result["final_verdict"]
        self.assertEqual(verdict["risk_category"], "Low")
        self.assertEqual(verdict["recommendation"], "Approve")
        self.assertLess(verdict["probability_of_default"], 0.20)
        print(f"  ✓ Person A approved with PD = {verdict['probability_of_default']:.4f}.")

    def test_05_orchestrator_person_b_high_risk(self):
        """Test end-to-end evaluation of Person B (High Risk)."""
        person_b = SAMPLE_PERSONAS["person_b_high_risk"]["data"]
        result = self.orchestrator.evaluate_application(person_b, selected_model="xgboost")

        self.assertEqual(result["orchestrator_status"], "COMPLETED")
        verdict = result["final_verdict"]
        self.assertEqual(verdict["risk_category"], "High")
        self.assertEqual(verdict["recommendation"], "Reject")
        self.assertGreaterEqual(verdict["probability_of_default"], 0.50)
        print(f"  ✓ Person B rejected with PD = {verdict['probability_of_default']:.4f}.")

    def test_06_orchestrator_person_c_medium_risk(self):
        """Test end-to-end evaluation of Person C (Medium Risk -> Approve with safeguards)."""
        person_c = SAMPLE_PERSONAS["person_c_medium_risk"]["data"]
        result = self.orchestrator.evaluate_application(person_c, selected_model="xgboost")

        self.assertEqual(result["orchestrator_status"], "COMPLETED")
        verdict = result["final_verdict"]
        self.assertEqual(verdict["risk_category"], "Medium")
        self.assertEqual(verdict["recommendation"], "Approve with safeguards")
        self.assertTrue(len(verdict["safeguards_checklist"]) > 0)
        print(f"  ✓ Person C approved with {len(verdict['safeguards_checklist'])} safeguards (PD = {verdict['probability_of_default']:.4f}).")

    def test_07_orchestrator_anomaly_halt(self):
        """Test orchestrator handles anomaly gracefully without crashing."""
        person_d = SAMPLE_PERSONAS["person_d_anomaly_typo"]["data"]
        result = self.orchestrator.evaluate_application(person_d, selected_model="xgboost")

        self.assertEqual(result["orchestrator_status"], "HALTED_BY_DATA_AGENT")
        verdict = result["final_verdict"]
        self.assertEqual(verdict["status"], "REJECTED_ON_VALIDATION")
        print("  ✓ Orchestrator successfully halted on ₹50 crore anomaly without crash.")

    def test_08_batch_evaluation(self):
        """Test batch portfolio evaluation."""
        batch_records = [
            SAMPLE_PERSONAS["person_a_low_risk"]["data"],
            SAMPLE_PERSONAS["person_b_high_risk"]["data"],
            SAMPLE_PERSONAS["person_c_medium_risk"]["data"],
        ]
        df = pd.DataFrame(batch_records)
        results_df, summary = self.orchestrator.evaluate_batch(df, selected_model="xgboost")

        self.assertEqual(len(results_df), 3)
        self.assertEqual(summary["total_processed"], 3)
        self.assertIn("average_portfolio_pd", summary)
        print(f"  ✓ Batch evaluation passed for {summary['total_processed']} applicants.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
