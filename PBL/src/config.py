"""
System Configuration & Hyperparameters
AI-Based Credit Risk Evaluation System
"""

import os
from pathlib import Path

# Ensure writable matplotlib config directory
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.makedirs("/tmp/matplotlib", exist_ok=True)

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
SAVED_MODELS_DIR = MODELS_DIR / "saved_models"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure runtime directories exist
SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Dataset file paths
RAW_DATA_PATH = DATA_DIR / "credit_risk_data.csv"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Features Configuration
RAW_NUMERICAL_FEATURES = [
    "monthly_income",
    "monthly_debt",
    "age",
    "employment_months",
    "credit_score",
    "credit_utilisation_pct",
    "loan_amount",
    "loan_tenure_months",
]

RAW_CATEGORICAL_FEATURES = [
    "employment_type",      # 'salaried', 'self_employed', 'business', 'unemployed'
    "repayment_history",    # 'positive', 'mostly_positive', 'irregular', 'poor'
    "loan_purpose",         # 'personal', 'home_improvement', 'education', 'business', 'debt_consolidation'
]

TARGET_COLUMN = "loan_default"  # 1 = default (high risk), 0 = repaid (low risk)

# Final Engineered Feature Names used by ML Models
MODEL_FEATURES = [
    "monthly_income",
    "monthly_debt",
    "age",
    "employment_months",
    "credit_score",
    "credit_utilisation_pct",
    "loan_amount",
    "loan_tenure_months",
    "dti_ratio",                     # monthly_debt / monthly_income
    "loan_to_income_ratio",          # loan_amount / (monthly_income * 12)
    "repayment_score",               # mapped numerical score 1-4
    "employment_stability_score",    # composite metric
    "employment_type_salaried",
    "employment_type_self_employed",
    "employment_type_business",
    "employment_type_unemployed",
    "loan_purpose_business",
    "loan_purpose_debt_consolidation",
    "loan_purpose_education",
    "loan_purpose_home_improvement",
    "loan_purpose_personal",
]

# Risk Categorization Thresholds (Probability of Default)
PD_LOW_THRESHOLD = 0.20       # PD < 0.20 -> Low Risk
PD_HIGH_THRESHOLD = 0.50      # PD >= 0.50 -> High Risk, [0.20, 0.50) -> Medium Risk

# Anomaly Rules and Boundaries
ANOMALY_RULES = {
    "monthly_income": {"min": 5_000, "max": 10_000_000, "warn_above": 2_500_000},
    "age": {"min": 18, "max": 80},
    "monthly_debt": {"min": 0, "max": 5_000_000},
    "credit_score": {"min": 300, "max": 900},
    "credit_utilisation_pct": {"min": 0.0, "max": 150.0, "warn_above": 90.0},
    "employment_months": {"min": 0, "max": 600},
    "loan_amount": {"min": 10_000, "max": 50_000_000},
    "loan_tenure_months": {"min": 6, "max": 360},
}

# Repayment History Mapping
REPAYMENT_HISTORY_MAP = {
    "positive": 4.0,
    "mostly_positive": 3.0,
    "irregular": 2.0,
    "poor": 1.0,
}

# Recommendation Tiers
DECISION_APPROVE = "Approve"
DECISION_SAFEGUARDS = "Approve with safeguards"
DECISION_REJECT = "Reject"

# Standard Safeguards for Medium Risk applicants
STANDARD_SAFEGUARDS = [
    "Verify recent 6-month bank statements and employer tax filings (Form 16 / ITR).",
    "Require a co-applicant or personal guarantor with credit score > 750.",
    "Restrict Loan-to-Value (LTV) or cap loan amount to 80% of requested value.",
    "Mandate electronic auto-debit (e-NACH mandate) on primary salary/revenue account.",
    "Introduce a 6-month loan repayment milestone review before tenure extension.",
]
