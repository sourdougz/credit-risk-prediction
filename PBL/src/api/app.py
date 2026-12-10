"""
FastAPI Backend Application
Exposes REST endpoints for the Multi-Agent Credit Risk Evaluation System.
"""

from datetime import datetime
import json
from typing import Any, Dict, List, Optional
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import METRICS_PATH
from src.orchestrator import EnterpriseAgentOrchestrator
from src.pipeline.retrain import ControlledRetrainingPipeline


app = FastAPI(
    title="AI Credit Risk Multi-Agent Evaluation API",
    description="Enterprise Multi-Agent Credit Risk Evaluation System powered by Data Agent, ML Risk Agent, and Report Agent.",
    version="1.0.0",
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"

# Enable CORS for local and external web frontends
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Orchestrator and Retraining pipeline singletons
orchestrator = EnterpriseAgentOrchestrator(default_model="xgboost")
retrain_pipeline = ControlledRetrainingPipeline()


# --- Pydantic Data Schemas ---
class ApplicantDataSchema(BaseModel):
    monthly_income: float = Field(..., example=60000.0, description="Monthly gross income in INR")
    monthly_debt: float = Field(..., example=15000.0, description="Existing monthly debt obligations in INR")
    age: int = Field(..., example=32, description="Applicant age (years)")
    employment_months: int = Field(..., example=24, description="Tenure in current employment (months)")
    credit_score: int = Field(..., example=720, description="CIBIL / Credit bureau score (300-850)")
    credit_utilisation_pct: float = Field(..., example=32.5, description="Credit card utilization percentage (0-100%)")
    loan_amount: float = Field(..., example=300000.0, description="Requested loan amount in INR")
    loan_tenure_months: int = Field(..., example=36, description="Requested repayment period (months)")
    employment_type: str = Field("salaried", example="salaried", description="'salaried', 'self_employed', 'business', or 'unemployed'")
    repayment_history: str = Field("mostly_positive", example="positive", description="'positive', 'mostly_positive', 'irregular', or 'poor'")
    loan_purpose: str = Field("personal", example="personal", description="'personal', 'home_improvement', 'education', 'business', 'debt_consolidation'")


class EvaluationRequest(BaseModel):
    applicant: ApplicantDataSchema
    selected_model: Optional[str] = Field("xgboost", example="xgboost", description="'xgboost', 'random_forest', or 'logistic_regression'")
    application_id: Optional[str] = Field(None, example="APP-2026-1001")


class BatchEvaluationRequest(BaseModel):
    applicants: List[ApplicantDataSchema]
    selected_model: Optional[str] = "xgboost"


# --- Pre-configured Persona Profiles from Document ---
SAMPLE_PERSONAS = {
    "person_a_low_risk": {
        "title": "Person A (Lower Credit Risk)",
        "description": "Stable salaried income, low debt obligations, long employment tenure, strong credit history.",
        "data": {
            "monthly_income": 95000.0,
            "monthly_debt": 12000.0,
            "age": 36,
            "employment_months": 72,
            "credit_score": 780,
            "credit_utilisation_pct": 18.0,
            "loan_amount": 400000.0,
            "loan_tenure_months": 36,
            "employment_type": "salaried",
            "repayment_history": "positive",
            "loan_purpose": "home_improvement",
        }
    },
    "person_b_high_risk": {
        "title": "Person B (Higher Credit Risk)",
        "description": "Irregular income, high existing debt, poor repayment history, high credit utilisation.",
        "data": {
            "monthly_income": 38000.0,
            "monthly_debt": 28000.0,
            "age": 27,
            "employment_months": 8,
            "credit_score": 540,
            "credit_utilisation_pct": 88.5,
            "loan_amount": 350000.0,
            "loan_tenure_months": 24,
            "employment_type": "self_employed",
            "repayment_history": "poor",
            "loan_purpose": "debt_consolidation",
        }
    },
    "person_c_medium_risk": {
        "title": "Person C (Approve With Safeguards)",
        "description": "Moderate income (₹60k), 6 months tenure, ₹20k debt, high credit utilisation (70%), mostly positive repayment (PDF Page 7 example: PD ~ 0.27).",
        "data": {
            "monthly_income": 60000.0,
            "monthly_debt": 20000.0,
            "age": 29,
            "employment_months": 6,
            "credit_score": 645,
            "credit_utilisation_pct": 70.0,
            "loan_amount": 250000.0,
            "loan_tenure_months": 36,
            "employment_type": "salaried",
            "repayment_history": "mostly_positive",
            "loan_purpose": "personal",
        }
    },
    "person_d_anomaly_typo": {
        "title": "Person D (Critical Anomaly Typo - ₹50 Crore)",
        "description": "Typo scenario from document Section 8: Monthly income entered as ₹50 Crore (500,000,000 INR).",
        "data": {
            "monthly_income": 500000000.0,
            "monthly_debt": 25000.0,
            "age": 30,
            "employment_months": 24,
            "credit_score": 710,
            "credit_utilisation_pct": 25.0,
            "loan_amount": 500000.0,
            "loan_tenure_months": 36,
            "employment_type": "salaried",
            "repayment_history": "positive",
            "loan_purpose": "personal",
        }
    }
}


# --- REST Endpoints ---
@app.get("/")
def read_root():
    return FileResponse(DASHBOARD_DIR / "index.html")


@app.get("/api/portfolio/sample")
def get_sample_portfolio(size: int = 50):
    """Returns a deterministic sample from the historical dataset for batch evaluation."""
    import pandas as pd
    from src.config import RAW_DATA_PATH
    if not RAW_DATA_PATH.exists():
        raise HTTPException(status_code=404, detail="Historical dataset not found.")
    df = pd.read_csv(RAW_DATA_PATH)
    size = max(1, min(size, 250, len(df)))
    return {"available": len(df), "applicants": df.sample(n=size, random_state=42).drop(columns=["loan_default"], errors="ignore").to_dict(orient="records")}


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "agents": {
            "orchestrator": "READY",
            "data_agent": "READY",
            "ml_risk_agent": "READY",
            "report_agent": "READY",
        },
        "models_loaded": list(orchestrator.ml_risk_agent.models.keys()),
    }


@app.get("/api/sample-applicants")
def get_sample_personas():
    """Returns preset applicant profiles for demonstration and testing."""
    return SAMPLE_PERSONAS


@app.post("/api/evaluate")
def evaluate_loan_application(request: EvaluationRequest):
    """
    Submits a loan application to the Enterprise Agent Orchestrator.
    Executes Data Agent -> ML Risk Agent -> Report Agent sequentially.
    """
    try:
        raw_dict = request.applicant.model_dump()
        result = orchestrator.evaluate_application(
            applicant_data=raw_dict,
            selected_model=request.selected_model or "xgboost",
            application_id=request.application_id,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Orchestration failure: {str(e)}")


@app.post("/api/evaluate-batch")
def evaluate_batch_applications(request: BatchEvaluationRequest):
    """Evaluates a batch of applicants and aggregates portfolio risk statistics."""
    try:
        records = [a.model_dump() for a in request.applicants]
        df = pd.DataFrame(records)
        results_df, summary = orchestrator.evaluate_batch(df, selected_model=request.selected_model or "xgboost")
        return {
            "portfolio_summary": summary,
            "individual_evaluations": results_df.to_dict(orient="records"),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch evaluation failure: {str(e)}")


@app.get("/api/models/metrics")
def get_model_benchmarks():
    """Returns benchmark comparison metrics across Logistic Regression, Random Forest, and XGBoost."""
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Metrics file not found. Train models first.")
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)
    return metrics


@app.post("/api/retrain")
def trigger_continuous_retraining():
    """Triggers the continuous improvement pipeline with institutional validation gates."""
    try:
        audit_result = retrain_pipeline.run_retraining()
        return audit_result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retraining failure: {str(e)}")


app.mount("/", StaticFiles(directory=DASHBOARD_DIR, html=True), name="dashboard")
